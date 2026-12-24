package db

import (
	"database/sql"
	"path/filepath"
	"testing"
)

func TestOpenIdempotentAndAllTablesExist(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "sub", "app.db")

	d1, err := Open(dbPath)
	if err != nil {
		t.Fatalf("first Open failed: %v", err)
	}
	if err := d1.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}

	// 重复打开幂等
	d2, err := Open(dbPath)
	if err != nil {
		t.Fatalf("second Open failed: %v", err)
	}
	defer d2.Close()

	wantTables := []string{
		"settings",
		"models",
		"datasets",
		"training_runs",
		"training_metrics",
		"adapters",
		"export_jobs",
		"chat_sessions",
		"chat_messages",
	}

	rows, err := d2.SQL().Query(`SELECT name FROM sqlite_master WHERE type = 'table'`)
	if err != nil {
		t.Fatalf("query sqlite_master failed: %v", err)
	}
	defer rows.Close()

	found := map[string]bool{}
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			t.Fatalf("scan table name failed: %v", err)
		}
		found[name] = true
	}
	if err := rows.Err(); err != nil {
		t.Fatalf("rows error: %v", err)
	}

	for _, tbl := range wantTables {
		if !found[tbl] {
			t.Fatalf("missing required table %q (found: %v)", tbl, found)
		}
	}

	var journalMode string
	if err := d2.SQL().QueryRow(`PRAGMA journal_mode;`).Scan(&journalMode); err != nil {
		t.Fatalf("PRAGMA journal_mode failed: %v", err)
	}
	if journalMode != "wal" {
		t.Fatalf("journal_mode = %q, want wal", journalMode)
	}

	var fk int
	if err := d2.SQL().QueryRow(`PRAGMA foreign_keys;`).Scan(&fk); err != nil {
		t.Fatalf("PRAGMA foreign_keys failed: %v", err)
	}
	if fk != 1 {
		t.Fatalf("foreign_keys = %d, want 1", fk)
	}
}

func TestForeignKeysAndSelfReferences(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "app.db")
	d, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer d.Close()

	s := d.SQL()

	// 外键约束生效：training_metrics 引用不存在的 run_id 应失败
	_, err = s.Exec(`INSERT INTO training_metrics (run_id, step, split, loss, ts) VALUES ('missing-run', 1, 'train', 1.23, 1000)`)
	if err == nil {
		t.Fatalf("expected foreign key error inserting orphan training_metrics")
	}

	// datasets.parent_dataset_id 支持 NULL 与关联父记录
	if _, err := s.Exec(`
		INSERT INTO datasets (id, name, parent_dataset_id, dir_path, format_type, train_count, valid_count, test_count, pending_count, status, created_at)
		VALUES ('ds-1', 'v1', NULL, '/tmp/ds-1', 'messages', 10, 2, 0, 0, 'ready', 1000)
	`); err != nil {
		t.Fatalf("insert root dataset failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO datasets (id, name, parent_dataset_id, dir_path, format_type, train_count, valid_count, test_count, pending_count, status, created_at)
		VALUES ('ds-2', 'v2', 'ds-1', '/tmp/ds-2', 'messages', 12, 2, 0, 0, 'ready', 1001)
	`); err != nil {
		t.Fatalf("insert child dataset failed: %v", err)
	}

	// 验证子数据集指向不存在的父数据集时被外键拒绝
	if _, err := s.Exec(`
		INSERT INTO datasets (id, name, parent_dataset_id, dir_path, format_type, status, created_at)
		VALUES ('ds-bad', 'bad', 'ds-nope', '/tmp/ds-bad', 'messages', 'ready', 1002)
	`); err == nil {
		t.Fatalf("expected foreign key error for nonexistent parent_dataset_id")
	}

	// 插入模型与 training_runs（parent_run_id 为空与非空）
	if _, err := s.Exec(`
		INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		VALUES ('m-1', 'mlx-community/Qwen2.5-3B-Instruct-4bit', '/tmp/m-1', 'qwen2', 4, 1800000000, 'hf', 1000)
	`); err != nil {
		t.Fatalf("insert model failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO training_runs (id, name, parent_run_id, parent_checkpoint, base_model_id, dataset_id, adapter_dir, config_yaml, mode, status, started_at)
		VALUES ('run-1', 'base run', NULL, NULL, 'm-1', 'ds-1', '/tmp/run-1', 'iters: 100', 'qlora', 'completed', 1000)
	`); err != nil {
		t.Fatalf("insert root training_run failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO training_runs (id, name, parent_run_id, parent_checkpoint, base_model_id, dataset_id, adapter_dir, config_yaml, mode, status, started_at)
		VALUES ('run-2', 'resume run', 'run-1', '0000100_adapters.safetensors', 'm-1', 'ds-2', '/tmp/run-2', 'iters: 200', 'qlora', 'running', 2000)
	`); err != nil {
		t.Fatalf("insert child training_run failed: %v", err)
	}

	var parentID sql.NullString
	if err := s.QueryRow(`SELECT parent_run_id FROM training_runs WHERE id = 'run-2'`).Scan(&parentID); err != nil {
		t.Fatalf("query parent_run_id failed: %v", err)
	}
	if !parentID.Valid || parentID.String != "run-1" {
		t.Fatalf("parent_run_id = %+v, want run-1", parentID)
	}

	// 验证级联删除：删除 training_run 后对应 training_metrics 自动删除
	if _, err := s.Exec(`INSERT INTO training_metrics (run_id, step, split, loss, lr, it_per_sec, tok_per_sec, peak_mem_gb, ts) VALUES ('run-2', 10, 'train', 1.5, 1e-5, 2.0, 100.0, 6.2, 2001)`); err != nil {
		t.Fatalf("insert training_metrics failed: %v", err)
	}
	if _, err := s.Exec(`DELETE FROM training_runs WHERE id = 'run-2'`); err != nil {
		t.Fatalf("delete training_run failed: %v", err)
	}
	var metricCount int
	if err := s.QueryRow(`SELECT COUNT(*) FROM training_metrics WHERE run_id = 'run-2'`).Scan(&metricCount); err != nil {
		t.Fatalf("count metrics failed: %v", err)
	}
	if metricCount != 0 {
		t.Fatalf("expected cascade delete of training_metrics, got count=%d", metricCount)
	}

	// 验证 adapters / export_jobs / chat_sessions / chat_messages 字段与级联删除
	if _, err := s.Exec(`INSERT INTO adapters (id, name, run_id, base_model_id, adapter_path, best_checkpoint, notes, created_at) VALUES ('ad-1', 'v1', 'run-1', 'm-1', '/tmp/ad-1', '0000100_adapters.safetensors', 'good', 1000)`); err != nil {
		t.Fatalf("insert adapter failed: %v", err)
	}
	if _, err := s.Exec(`INSERT INTO export_jobs (id, kind, source_model_id, adapter_id, checkpoint, target_format, output_path, status, error_summary, created_at) VALUES ('exp-1', 'gguf', 'm-1', 'ad-1', '0000100_adapters.safetensors', 'Q4_K_M', '/tmp/out.gguf', 'completed', NULL, 1000)`); err != nil {
		t.Fatalf("insert export_job failed: %v", err)
	}
	if _, err := s.Exec(`INSERT INTO chat_sessions (id, title, system_prompt, model_label, created_at, updated_at) VALUES ('cs-1', '测试会话', '你是助手', 'qwen', 1000, 1000)`); err != nil {
		t.Fatalf("insert chat_session failed: %v", err)
	}
	if _, err := s.Exec(`INSERT INTO chat_messages (id, session_id, role, content, reasoning, ttft_ms, tok_per_sec, model_label, created_at) VALUES ('cm-1', 'cs-1', 'assistant', '你好', '思考', 120, 42.5, 'qwen', 1001)`); err != nil {
		t.Fatalf("insert chat_message failed: %v", err)
	}
	if _, err := s.Exec(`DELETE FROM chat_sessions WHERE id = 'cs-1'`); err != nil {
		t.Fatalf("delete chat_session failed: %v", err)
	}
	var msgCount int
	if err := s.QueryRow(`SELECT COUNT(*) FROM chat_messages WHERE session_id = 'cs-1'`).Scan(&msgCount); err != nil {
		t.Fatalf("count chat_messages failed: %v", err)
	}
	if msgCount != 0 {
		t.Fatalf("expected cascade delete of chat_messages, got %d", msgCount)
	}
}
