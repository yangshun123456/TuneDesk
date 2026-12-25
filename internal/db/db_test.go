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
		"kb_bases",
		"kb_documents",
		"kb_chunks",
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

func TestMigrateV1ToV2PreservesDataAndIdempotent(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "legacy-v1.db")

	raw, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open raw sqlite failed: %v", err)
	}
	raw.SetMaxOpenConns(1)
	if _, err := raw.Exec(`PRAGMA foreign_keys = ON;`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Exec(`CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at INTEGER NOT NULL);`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Exec(initMigrationSQL); err != nil {
		_ = raw.Close()
		t.Fatalf("exec 001_init.sql failed: %v", err)
	}
	if _, err := raw.Exec(`INSERT INTO schema_migrations (version, applied_at) VALUES (1, 1000);`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Exec(`INSERT INTO settings (key, value) VALUES ('theme', 'fog-white');`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Exec(`INSERT INTO chat_sessions (id, title, system_prompt, model_label, created_at, updated_at) VALUES ('cs-legacy', '历史会话', 'sys', 'qwen', 1000, 1001);`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if _, err := raw.Exec(`INSERT INTO chat_messages (id, session_id, role, content, created_at) VALUES ('cm-legacy', 'cs-legacy', 'assistant', '旧回复', 1002);`); err != nil {
		_ = raw.Close()
		t.Fatal(err)
	}
	if err := raw.Close(); err != nil {
		t.Fatal(err)
	}

	d1, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open upgrade v1->v2 failed: %v", err)
	}
	if err := d1.Close(); err != nil {
		t.Fatalf("close after upgrade failed: %v", err)
	}

	// 重复打开应保持幂等
	d2, err := Open(dbPath)
	if err != nil {
		t.Fatalf("reopen v2 failed: %v", err)
	}
	defer d2.Close()

	s := d2.SQL()

	var theme string
	if err := s.QueryRow(`SELECT value FROM settings WHERE key = 'theme'`).Scan(&theme); err != nil {
		t.Fatalf("legacy settings row lost: %v", err)
	}
	if theme != "fog-white" {
		t.Fatalf("theme = %q, want fog-white", theme)
	}

	var content string
	var citations sql.NullString
	if err := s.QueryRow(`SELECT content, citations_json FROM chat_messages WHERE id = 'cm-legacy'`).Scan(&content, &citations); err != nil {
		t.Fatalf("query legacy chat_message with citations_json failed: %v", err)
	}
	if content != "旧回复" || citations.Valid {
		t.Fatalf("unexpected legacy row: content=%q citations=%+v", content, citations)
	}

	// citations_json 列可写入
	if _, err := s.Exec(`UPDATE chat_messages SET citations_json = '[{"doc_id":"d1"}]' WHERE id = 'cm-legacy'`); err != nil {
		t.Fatalf("update citations_json failed: %v", err)
	}

	// schema_migrations 应记录版本 1 与 2
	var migCount int
	if err := s.QueryRow(`SELECT COUNT(*) FROM schema_migrations WHERE version IN (1, 2)`).Scan(&migCount); err != nil {
		t.Fatalf("count schema_migrations failed: %v", err)
	}
	if migCount != 2 {
		t.Fatalf("schema_migrations count = %d, want 2", migCount)
	}

	// 验证索引 idx_kb_chunks_kb_doc 存在
	var idxName string
	if err := s.QueryRow(`SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_kb_chunks_kb_doc'`).Scan(&idxName); err != nil {
		t.Fatalf("expected index idx_kb_chunks_kb_doc to exist: %v", err)
	}
}

func TestKnowledgeBaseCascadeAndForeignKeys(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "kb.db")
	d, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer d.Close()

	s := d.SQL()

	// 外键拒绝孤儿 kb_documents / kb_chunks
	if _, err := s.Exec(`
		INSERT INTO kb_documents (id, kb_id, file_name, source_path, file_type, status, created_at)
		VALUES ('doc-orphan', 'kb-missing', 'a.txt', '/tmp/a.txt', 'txt', 'ready', 1000)
	`); err == nil {
		t.Fatalf("expected foreign key error for orphan kb_documents")
	}

	if _, err := s.Exec(`
		INSERT INTO kb_bases (id, name, description, embed_model, chunk_size, chunk_overlap, created_at, updated_at)
		VALUES ('kb-1', '产品手册', '内部文档', 'BAAI/bge-small-zh-v1.5', 500, 80, 1000, 1000)
	`); err != nil {
		t.Fatalf("insert kb_base failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO kb_documents (id, kb_id, file_name, source_path, file_type, size_bytes, chunk_count, indexed_with_vec, status, created_at)
		VALUES ('doc-1', 'kb-1', 'guide.md', '/tmp/guide.md', 'md', 1024, 1, 1, 'ready', 1001)
	`); err != nil {
		t.Fatalf("insert kb_document failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO kb_chunks (id, kb_id, doc_id, chunk_index, content, embedding, embed_dim, created_at)
		VALUES ('chk-1', 'kb-1', 'doc-1', 0, '你好世界', X'0000803F', 1, 1002)
	`); err != nil {
		t.Fatalf("insert kb_chunk failed: %v", err)
	}

	if _, err := s.Exec(`
		INSERT INTO kb_chunks (id, kb_id, doc_id, chunk_index, content, embed_dim, created_at)
		VALUES ('chk-orphan', 'kb-1', 'doc-missing', 1, '孤儿', 0, 1003)
	`); err == nil {
		t.Fatalf("expected foreign key error for orphan kb_chunks")
	}

	// 删除 kb_document 应级联删除 kb_chunks
	if _, err := s.Exec(`DELETE FROM kb_documents WHERE id = 'doc-1'`); err != nil {
		t.Fatalf("delete kb_document failed: %v", err)
	}
	var chunkCount int
	if err := s.QueryRow(`SELECT COUNT(*) FROM kb_chunks WHERE doc_id = 'doc-1'`).Scan(&chunkCount); err != nil {
		t.Fatalf("count chunks failed: %v", err)
	}
	if chunkCount != 0 {
		t.Fatalf("expected cascade delete of kb_chunks on doc delete, got %d", chunkCount)
	}

	// 重新插入文档与切片，删除 kb_base 应同时级联删除文档与切片
	if _, err := s.Exec(`
		INSERT INTO kb_documents (id, kb_id, file_name, source_path, file_type, status, created_at)
		VALUES ('doc-2', 'kb-1', 'faq.txt', '/tmp/faq.txt', 'txt', 'ready', 1004)
	`); err != nil {
		t.Fatalf("insert second kb_document failed: %v", err)
	}
	if _, err := s.Exec(`
		INSERT INTO kb_chunks (id, kb_id, doc_id, chunk_index, content, embed_dim, created_at)
		VALUES ('chk-2', 'kb-1', 'doc-2', 0, 'FAQ 内容', 0, 1005)
	`); err != nil {
		t.Fatalf("insert second kb_chunk failed: %v", err)
	}
	if _, err := s.Exec(`DELETE FROM kb_bases WHERE id = 'kb-1'`); err != nil {
		t.Fatalf("delete kb_base failed: %v", err)
	}
	var docCount int
	if err := s.QueryRow(`SELECT COUNT(*) FROM kb_documents WHERE kb_id = 'kb-1'`).Scan(&docCount); err != nil {
		t.Fatalf("count docs failed: %v", err)
	}
	if err := s.QueryRow(`SELECT COUNT(*) FROM kb_chunks WHERE kb_id = 'kb-1'`).Scan(&chunkCount); err != nil {
		t.Fatalf("count chunks after base delete failed: %v", err)
	}
	if docCount != 0 || chunkCount != 0 {
		t.Fatalf("expected cascade delete on kb_base delete, got docs=%d chunks=%d", docCount, chunkCount)
	}
}
