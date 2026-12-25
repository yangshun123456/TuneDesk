package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/task"
	"mlx-workbench/internal/train"
)

type fakeKeychain struct {
	mu    sync.Mutex
	items map[string]string
}

func newFakeKeychain() *fakeKeychain {
	return &fakeKeychain{items: make(map[string]string)}
}

func (f *fakeKeychain) key(service, account string) string {
	return service + "::" + account
}

func (f *fakeKeychain) Get(service, account string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	v, ok := f.items[f.key(service, account)]
	if !ok {
		return "", config.ErrTokenNotFound
	}
	return v, nil
}

func (f *fakeKeychain) Set(service, account, value string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.items[f.key(service, account)] = value
	return nil
}

func (f *fakeKeychain) Delete(service, account string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.items, f.key(service, account))
	return nil
}

func TestAppVersion(t *testing.T) {
	app := NewApp()
	if got := app.AppVersion(); got != "0.1.0" {
		t.Fatalf("AppVersion() = %q, want %q", got, "0.1.0")
	}
}

func TestAppInitWithPaths(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)

	app := NewApp()
	app.tokenBackend = newFakeKeychain()

	if err := app.InitWithPaths(paths); err != nil {
		t.Fatalf("InitWithPaths() error = %v", err)
	}
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("shutdown() panicked: %v", r)
		}
	}()
	defer app.shutdown(context.Background())

	// 数据库文件已创建且迁移表已就绪
	if _, err := os.Stat(paths.DBPath); err != nil {
		t.Fatalf("expected db file %q to exist: %v", paths.DBPath, err)
	}
	var tableCount int
	if err := app.db.SQL().QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('models','datasets','training_runs','training_metrics','adapters','export_jobs','chat_sessions','chat_messages')`).Scan(&tableCount); err != nil {
		t.Fatalf("query migrated tables failed: %v", err)
	}
	if tableCount != 8 {
		t.Fatalf("migrated table count = %d, want 8", tableCount)
	}

	// 内嵌 Python 脚本已同步
	for _, name := range []string{"runtime_probe.py", "hf_helper.py", "tokenizer_helper.py", "compare_helper.py"} {
		scriptPath := filepath.Join(paths.ScriptsDir, name)
		if info, err := os.Stat(scriptPath); err != nil || info.Size() == 0 {
			t.Fatalf("expected synced script %q to exist and be non-empty: info=%v err=%v", scriptPath, info, err)
		}
	}

	// 初始 Settings 与默认值一致
	cfg, err := app.SettingsGet()
	if err != nil {
		t.Fatalf("SettingsGet() error = %v", err)
	}
	if cfg.HFEndpoint != config.DefaultHFEndpoint {
		t.Fatalf("HFEndpoint = %q, want %q", cfg.HFEndpoint, config.DefaultHFEndpoint)
	}
	if cfg.PyPIMirror != config.DefaultPyPIMirror {
		t.Fatalf("PyPIMirror = %q, want %q", cfg.PyPIMirror, config.DefaultPyPIMirror)
	}
	if cfg.ArtifactsRoot != paths.DefaultArtifactsDir {
		t.Fatalf("ArtifactsRoot = %q, want %q", cfg.ArtifactsRoot, paths.DefaultArtifactsDir)
	}

	// Token 状态仅返回布尔值与来源，绝不回传明文
	if err := app.SettingsSetHFToken("hf_test_secret_123456"); err != nil {
		t.Fatalf("SettingsSetHFToken() error = %v", err)
	}
	tokStatus, err := app.SettingsGetHFTokenStatus()
	if err != nil {
		t.Fatalf("SettingsGetHFTokenStatus() error = %v", err)
	}
	if !tokStatus.Configured || tokStatus.Source != config.TokenSourceKeychain {
		t.Fatalf("unexpected token status: %+v", tokStatus)
	}
	if err := app.SettingsDeleteHFToken(); err != nil {
		t.Fatalf("SettingsDeleteHFToken() error = %v", err)
	}
	tokStatus, err = app.SettingsGetHFTokenStatus()
	if err != nil {
		t.Fatalf("SettingsGetHFTokenStatus() after delete error = %v", err)
	}
	if tokStatus.Configured || tokStatus.Source != "" {
		t.Fatalf("expected empty token status after delete, got %+v", tokStatus)
	}

	// SysSnapshot 可正常返回硬件与磁盘快照
	snap, err := app.SysSnapshot()
	if err != nil {
		t.Fatalf("SysSnapshot() error = %v", err)
	}
	if snap.Arch == "" || snap.TotalMemBytes == 0 || snap.TotalDiskBytes == 0 {
		t.Fatalf("unexpected SysSnapshot: %+v", snap)
	}

	// 核心空状态 RPC 调用不 panic 且返回规范初值
	if app.TaskActive() != nil {
		t.Fatalf("expected nil active task on fresh init")
	}
	if logs := app.TaskLogs("missing"); len(logs) != 0 {
		t.Fatalf("expected empty task logs, got %d", len(logs))
	}
	if presets := app.ModelPresets(); len(presets) == 0 {
		t.Fatalf("expected non-empty model presets")
	}
	if st := app.ServerStatus(); st.Running {
		t.Fatalf("expected server stopped on fresh init, got %+v", st)
	}
	if snippets := app.ServerSnippets(); snippets.BaseURL == "" {
		t.Fatalf("expected non-empty snippets base url")
	}

	// shutdown 幂等调用不 panic
	app.shutdown(context.Background())
	app.shutdown(context.Background())
}

func TestRPCErrorWrapping(t *testing.T) {
	// context.Canceled 应编码为 code:"canceled" 且保留 Unwrap()
	canceledErr := rpcError(context.Canceled)
	if !errors.Is(canceledErr, context.Canceled) {
		t.Fatalf("expected wrapped error to match context.Canceled via errors.Is")
	}
	var canceledPayload rpcErrorPayload
	if err := json.Unmarshal([]byte(canceledErr.Error()), &canceledPayload); err != nil {
		t.Fatalf("expected JSON payload for canceled error, got %q: %v", canceledErr.Error(), err)
	}
	if canceledPayload.Code != "canceled" || canceledPayload.UserMessage != "操作已取消。" {
		t.Fatalf("unexpected canceled payload: %+v", canceledPayload)
	}

	// *task.ConflictError 应包含结构化 active_task 且保留 errors.As 匹配
	startedAt := time.Unix(1700000000, 0).UTC()
	origConflict := &task.ConflictError{
		Active: task.ActiveTask{
			ID:        "train-42",
			Kind:      task.KindTrain,
			Title:     "训练 Qwen2.5",
			StartedAt: startedAt,
			Progress:  0.35,
			Message:   "Iter 35/100",
		},
	}
	wrappedConflict := rpcError(origConflict)
	var asConflict *task.ConflictError
	if !errors.As(wrappedConflict, &asConflict) || asConflict.Active.ID != "train-42" {
		t.Fatalf("expected wrapped conflict error to match *task.ConflictError via errors.As")
	}
	var conflictPayload rpcErrorPayload
	if err := json.Unmarshal([]byte(wrappedConflict.Error()), &conflictPayload); err != nil {
		t.Fatalf("expected JSON payload for conflict error, got %q: %v", wrappedConflict.Error(), err)
	}
	if conflictPayload.Code != "task_conflict" {
		t.Fatalf("conflict code = %q, want %q", conflictPayload.Code, "task_conflict")
	}
	if conflictPayload.ActiveTask == nil {
		t.Fatalf("expected active_task in conflict payload, got %+v", conflictPayload)
	}
	if conflictPayload.ActiveTask.ID != "train-42" || conflictPayload.ActiveTask.Kind != task.KindTrain || conflictPayload.ActiveTask.Title != "训练 Qwen2.5" {
		t.Fatalf("unexpected active_task payload: %+v", conflictPayload.ActiveTask)
	}
}

func TestDBAccessAfterShutdown(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)

	app := NewApp()
	app.tokenBackend = newFakeKeychain()
	if err := app.InitWithPaths(paths); err != nil {
		t.Fatalf("InitWithPaths() error = %v", err)
	}

	app.shutdown(context.Background())

	diagPath := filepath.Join(home, "diag.zip")
	if err := app.EnvExportDiagnostics(diagPath); err == nil {
		t.Fatalf("expected EnvExportDiagnostics() after shutdown to return error")
	}
	if _, _, err := app.lookupModelMeta("model-1"); err == nil {
		t.Fatalf("expected lookupModelMeta() after shutdown to return error")
	}
	if _, err := app.lookupDatasetTrainCount("ds-1"); err == nil {
		t.Fatalf("expected lookupDatasetTrainCount() after shutdown to return error")
	}
	if _, err := app.EnvDetect(); err == nil {
		t.Fatalf("expected EnvDetect() after shutdown to return error")
	}
	if _, err := app.SettingsGet(); err == nil {
		t.Fatalf("expected SettingsGet() after shutdown to return error")
	}
	if _, err := app.ModelScanAndList(); err == nil {
		t.Fatalf("expected ModelScanAndList() after shutdown to return error")
	}
	if _, err := app.DatasetList(); err == nil {
		t.Fatalf("expected DatasetList() after shutdown to return error")
	}
	if _, err := app.TrainListRuns(); err == nil {
		t.Fatalf("expected TrainListRuns() after shutdown to return error")
	}
	if _, err := app.AdapterList(); err == nil {
		t.Fatalf("expected AdapterList() after shutdown to return error")
	}
	if _, err := app.ExportListJobs(); err == nil {
		t.Fatalf("expected ExportListJobs() after shutdown to return error")
	}
	if _, err := app.ChatListSessions(); err == nil {
		t.Fatalf("expected ChatListSessions() after shutdown to return error")
	}
	if err := app.EnvInstallKB(""); err == nil {
		t.Fatalf("expected EnvInstallKB() after shutdown to return error")
	}
	if err := app.EnvDownloadKBModel(); err == nil {
		t.Fatalf("expected EnvDownloadKBModel() after shutdown to return error")
	}
	if _, err := app.SelectFiles("选择文档", []string{"*.txt"}); err == nil {
		t.Fatalf("expected SelectFiles() after shutdown to return error")
	}
	if _, err := app.KBCreateBase("name", "desc", 0, 0); err == nil {
		t.Fatalf("expected KBCreateBase() after shutdown to return error")
	}
	if _, err := app.KBListBases(); err == nil {
		t.Fatalf("expected KBListBases() after shutdown to return error")
	}
	if _, err := app.KBRenameBase("kb-1", "name", "desc"); err == nil {
		t.Fatalf("expected KBRenameBase() after shutdown to return error")
	}
	if err := app.KBDeleteBase("kb-1"); err == nil {
		t.Fatalf("expected KBDeleteBase() after shutdown to return error")
	}
	if _, err := app.KBImportDocuments("kb-1", []string{filepath.Join(home, "a.txt")}); err == nil {
		t.Fatalf("expected KBImportDocuments() after shutdown to return error")
	}
	if _, err := app.KBListDocuments("kb-1"); err == nil {
		t.Fatalf("expected KBListDocuments() after shutdown to return error")
	}
	if err := app.KBDeleteDocument("doc-1"); err == nil {
		t.Fatalf("expected KBDeleteDocument() after shutdown to return error")
	}
	if _, err := app.KBBackfillEmbeddings("kb-1"); err == nil {
		t.Fatalf("expected KBBackfillEmbeddings() after shutdown to return error")
	}
	if _, err := app.KBSearch("kb-1", "query", 4); err == nil {
		t.Fatalf("expected KBSearch() after shutdown to return error")
	}
}

func TestAppKBCRUDAndSearch(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)

	app := NewApp()
	app.tokenBackend = newFakeKeychain()
	if err := app.InitWithPaths(paths); err != nil {
		t.Fatalf("InitWithPaths() error = %v", err)
	}
	defer app.shutdown(context.Background())

	var kbTableCount int
	if err := app.db.SQL().QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('kb_bases','kb_documents','kb_chunks')`).Scan(&kbTableCount); err != nil {
		t.Fatalf("query kb tables failed: %v", err)
	}
	if kbTableCount != 3 {
		t.Fatalf("kb table count = %d, want 3", kbTableCount)
	}

	// 无 Wails GUI 上下文时 SelectFiles 应安全返回错误，不 panic。
	if _, err := app.SelectFiles("选择文档", []string{"*.txt", "*.md"}); err == nil {
		t.Fatalf("expected SelectFiles() without runtime ctx to return error")
	}

	// buildFileFilters 正确过滤空白项。
	if got := buildFileFilters(nil); got != nil {
		t.Fatalf("buildFileFilters(nil) = %+v, want nil", got)
	}
	if got := buildFileFilters([]string{"  ", ""}); got != nil {
		t.Fatalf("buildFileFilters(blank) = %+v, want nil", got)
	}
	filters := buildFileFilters([]string{" *.txt ", "", "*.md"})
	if len(filters) != 1 || filters[0].Pattern != "*.txt;*.md" {
		t.Fatalf("unexpected buildFileFilters result: %+v", filters)
	}

	// 创建与查询知识库。
	base, err := app.KBCreateBase("产品手册", "内部文档库", 200, 40)
	if err != nil {
		t.Fatalf("KBCreateBase() error = %v", err)
	}
	if base.ID == "" || base.Name != "产品手册" || base.Description != "内部文档库" {
		t.Fatalf("unexpected created base: %+v", base)
	}

	bases, err := app.KBListBases()
	if err != nil {
		t.Fatalf("KBListBases() error = %v", err)
	}
	if len(bases) != 1 || bases[0].ID != base.ID {
		t.Fatalf("unexpected KBListBases(): %+v", bases)
	}

	// 重命名知识库。
	renamed, err := app.KBRenameBase(base.ID, "运维手册", "更新后的描述")
	if err != nil {
		t.Fatalf("KBRenameBase() error = %v", err)
	}
	if renamed.Name != "运维手册" || renamed.Description != "更新后的描述" {
		t.Fatalf("unexpected renamed base: %+v", renamed)
	}

	// 导入临时文本文件（未安装 kb-venv 时自动降级为 BM25）。
	docPath := filepath.Join(home, "deploy.txt")
	docContent := "MLX 工作台支持 Apple Silicon 统一内存本地微调，并可通过知识库关键词索引快速检索运维部署步骤。"
	if err := os.WriteFile(docPath, []byte(docContent), 0o600); err != nil {
		t.Fatalf("write temp doc failed: %v", err)
	}
	importRes, err := app.KBImportDocuments(base.ID, []string{docPath})
	if err != nil {
		t.Fatalf("KBImportDocuments() error = %v", err)
	}
	if len(importRes.Documents) != 1 {
		t.Fatalf("expected 1 imported document, got %+v", importRes)
	}
	doc := importRes.Documents[0]
	if doc.FileName != "deploy.txt" || doc.ChunkCount == 0 || doc.Status != "partial" {
		t.Fatalf("unexpected imported doc: %+v", doc)
	}
	if len(importRes.Warnings) == 0 {
		t.Fatalf("expected BM25 fallback warning when kb-venv is absent")
	}

	docs, err := app.KBListDocuments(base.ID)
	if err != nil {
		t.Fatalf("KBListDocuments() error = %v", err)
	}
	if len(docs) != 1 || docs[0].ID != doc.ID {
		t.Fatalf("unexpected KBListDocuments(): %+v", docs)
	}

	// 检索应回退 BM25 并命中导入内容。
	searchRes, err := app.KBSearch(base.ID, "运维部署步骤", 4)
	if err != nil {
		t.Fatalf("KBSearch() error = %v", err)
	}
	if searchRes.Mode != "bm25" || len(searchRes.Citations) == 0 {
		t.Fatalf("expected bm25 citations, got %+v", searchRes)
	}
	if searchRes.Citations[0].DocID != doc.ID || searchRes.Citations[0].DocName != "deploy.txt" {
		t.Fatalf("unexpected top citation: %+v", searchRes.Citations[0])
	}

	// 删除单条文档应清理对应切片。
	if err := app.KBDeleteDocument(doc.ID); err != nil {
		t.Fatalf("KBDeleteDocument() error = %v", err)
	}
	docsAfterDelete, err := app.KBListDocuments(base.ID)
	if err != nil {
		t.Fatalf("KBListDocuments() after delete error = %v", err)
	}
	if len(docsAfterDelete) != 0 {
		t.Fatalf("expected 0 docs after delete, got %+v", docsAfterDelete)
	}
	var chunkCount int
	if err := app.db.SQL().QueryRow(`SELECT COUNT(*) FROM kb_chunks WHERE kb_id = ?`, base.ID).Scan(&chunkCount); err != nil {
		t.Fatalf("count chunks failed: %v", err)
	}
	if chunkCount != 0 {
		t.Fatalf("expected 0 chunks after doc delete, got %d", chunkCount)
	}

	// 重新导入后删除知识库，验证外键级联清理。
	if _, err := app.KBImportDocuments(base.ID, []string{docPath}); err != nil {
		t.Fatalf("re-import KBImportDocuments() error = %v", err)
	}
	if err := app.KBDeleteBase(base.ID); err != nil {
		t.Fatalf("KBDeleteBase() error = %v", err)
	}
	basesAfterDelete, err := app.KBListBases()
	if err != nil {
		t.Fatalf("KBListBases() after delete error = %v", err)
	}
	if basesAfterDelete == nil || len(basesAfterDelete) != 0 {
		t.Fatalf("expected empty non-nil bases after delete, got %#v", basesAfterDelete)
	}
	var cascadeDocs, cascadeChunks int
	if err := app.db.SQL().QueryRow(`SELECT COUNT(*) FROM kb_documents WHERE kb_id = ?`, base.ID).Scan(&cascadeDocs); err != nil {
		t.Fatalf("count cascade docs failed: %v", err)
	}
	if err := app.db.SQL().QueryRow(`SELECT COUNT(*) FROM kb_chunks WHERE kb_id = ?`, base.ID).Scan(&cascadeChunks); err != nil {
		t.Fatalf("count cascade chunks failed: %v", err)
	}
	if cascadeDocs != 0 || cascadeChunks != 0 {
		t.Fatalf("expected cascade delete to remove docs & chunks, got docs=%d chunks=%d", cascadeDocs, cascadeChunks)
	}
}

func TestInitWithPathsRecoversStaleRunningRows(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs() error = %v", err)
	}

	seedDB, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open() error = %v", err)
	}
	const oldTS = int64(1700000000)
	if _, err := seedDB.SQL().Exec(
		`INSERT INTO training_runs (id, name, adapter_dir, config_yaml, mode, status, started_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?), (?, ?, ?, ?, ?, ?, ?)`,
		"run-running", "stale-run", "/tmp/a", "iters: 1", "lora", train.StatusRunning, oldTS,
		"run-done", "done-run", "/tmp/b", "iters: 1", "lora", train.StatusCompleted, oldTS,
	); err != nil {
		t.Fatalf("seed training_runs error = %v", err)
	}
	if _, err := seedDB.SQL().Exec(
		`INSERT INTO export_jobs (id, kind, target_format, output_path, status, created_at)
		 VALUES (?, ?, ?, ?, ?, ?), (?, ?, ?, ?, ?, ?)`,
		"job-running", "fuse", "mlx", "/tmp/out1", "running", oldTS,
		"job-done", "export_gguf", "q4_k_m", "/tmp/out2.gguf", "completed", oldTS,
	); err != nil {
		t.Fatalf("seed export_jobs error = %v", err)
	}
	_ = seedDB.Close()

	app := NewApp()
	app.tokenBackend = newFakeKeychain()
	if err := app.InitWithPaths(paths); err != nil {
		t.Fatalf("InitWithPaths() error = %v", err)
	}
	defer app.shutdown(context.Background())

	var runStatus, runErrSummary string
	var runFinishedAt *int64
	if err := app.db.SQL().QueryRow(
		`SELECT status, COALESCE(error_summary, ''), finished_at FROM training_runs WHERE id = 'run-running'`,
	).Scan(&runStatus, &runErrSummary, &runFinishedAt); err != nil {
		t.Fatalf("query stale training run: %v", err)
	}
	if runStatus != train.StatusStopped || runErrSummary != "上次应用异常退出，任务已中断" || runFinishedAt == nil || *runFinishedAt <= 0 {
		t.Fatalf("unexpected recovered training_run: status=%q err=%q finished_at=%v", runStatus, runErrSummary, runFinishedAt)
	}

	var doneRunStatus string
	if err := app.db.SQL().QueryRow(`SELECT status FROM training_runs WHERE id = 'run-done'`).Scan(&doneRunStatus); err != nil {
		t.Fatalf("query completed training run: %v", err)
	}
	if doneRunStatus != train.StatusCompleted {
		t.Fatalf("completed training_run mutated to %q", doneRunStatus)
	}

	var jobStatus, jobErrSummary string
	if err := app.db.SQL().QueryRow(
		`SELECT status, COALESCE(error_summary, '') FROM export_jobs WHERE id = 'job-running'`,
	).Scan(&jobStatus, &jobErrSummary); err != nil {
		t.Fatalf("query stale export job: %v", err)
	}
	if jobStatus != "stopped" || jobErrSummary != "上次应用异常退出，任务已中断" {
		t.Fatalf("unexpected recovered export_job: status=%q err=%q", jobStatus, jobErrSummary)
	}

	var doneJobStatus string
	if err := app.db.SQL().QueryRow(`SELECT status FROM export_jobs WHERE id = 'job-done'`).Scan(&doneJobStatus); err != nil {
		t.Fatalf("query completed export job: %v", err)
	}
	if doneJobStatus != "completed" {
		t.Fatalf("completed export_job mutated to %q", doneJobStatus)
	}

	// 再次初始化应幂等且不报错
	app.shutdown(context.Background())
	app2 := NewApp()
	app2.tokenBackend = newFakeKeychain()
	if err := app2.InitWithPaths(paths); err != nil {
		t.Fatalf("second InitWithPaths() error = %v", err)
	}
	defer app2.shutdown(context.Background())
	if app2.InitError() != "" {
		t.Fatalf("expected empty InitError after successful init, got %q", app2.InitError())
	}
}

func TestResolveTorchEstimateInputs(t *testing.T) {
	cases := []struct {
		name               string
		cfgProvider        string
		st                 env.Status
		fallbackTotalMemGB float64
		wantProvider       string
		wantBudgetGB       float64
	}{
		{
			name:               "explicit_cpu_overrides_cuda_and_ignores_vram",
			cfgProvider:        "cpu",
			st:                 env.Status{Provider: "cuda", VRAMGB: 8, TotalMemGB: 32},
			fallbackTotalMemGB: 16,
			wantProvider:       "cpu",
			wantBudgetGB:       24,
		},
		{
			name:               "explicit_gpu_provider_preserved_with_vram",
			cfgProvider:        "directml",
			st:                 env.Status{Provider: "cuda", VRAMGB: 8, TotalMemGB: 32},
			fallbackTotalMemGB: 16,
			wantProvider:       "directml",
			wantBudgetGB:       8,
		},
		{
			name:               "empty_provider_falls_back_to_detected_cuda_vram",
			cfgProvider:        "  ",
			st:                 env.Status{Provider: "cuda", VRAMGB: 12, TotalMemGB: 32},
			fallbackTotalMemGB: 16,
			wantProvider:       "cuda",
			wantBudgetGB:       12,
		},
		{
			name:               "empty_provider_detected_cpu_ignores_stale_vram",
			cfgProvider:        "",
			st:                 env.Status{Provider: "cpu", VRAMGB: 8, TotalMemGB: 20},
			fallbackTotalMemGB: 16,
			wantProvider:       "cpu",
			wantBudgetGB:       15,
		},
		{
			name:               "zero_vram_falls_back_to_detected_ram_budget",
			cfgProvider:        "",
			st:                 env.Status{Provider: "directml", VRAMGB: 0, TotalMemGB: 32},
			fallbackTotalMemGB: 16,
			wantProvider:       "directml",
			wantBudgetGB:       24,
		},
		{
			name:               "zero_detected_ram_falls_back_to_fallback_ram_budget",
			cfgProvider:        "CPU",
			st:                 env.Status{Provider: "cuda", VRAMGB: 8, TotalMemGB: 0},
			fallbackTotalMemGB: 16,
			wantProvider:       "CPU",
			wantBudgetGB:       12,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotProvider, gotBudget := resolveTorchEstimateInputs(tc.cfgProvider, tc.st, tc.fallbackTotalMemGB)
			if gotProvider != tc.wantProvider || gotBudget != tc.wantBudgetGB {
				t.Fatalf("resolveTorchEstimateInputs(%q, %+v, %v) = (%q, %v), want (%q, %v)",
					tc.cfgProvider, tc.st, tc.fallbackTotalMemGB, gotProvider, gotBudget, tc.wantProvider, tc.wantBudgetGB)
			}
		})
	}
}
