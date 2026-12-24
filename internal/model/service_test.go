package model

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

func newTestFixture(t *testing.T) (*Service, config.Paths, *config.Store, *db.DB, *task.Manager, string) {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs: %v", err)
	}
	cacheDir := filepath.Join(home, "hf-cache")
	mustMkdirAll(t, cacheDir)

	settings := config.NewStore(paths)
	cfg := config.DefaultSettings(paths)
	cfg.HFCacheDirs = []string{cacheDir}
	if err := settings.Save(cfg); err != nil {
		t.Fatalf("settings.Save: %v", err)
	}

	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })

	tasks := task.NewManager(nil)
	envSvc := env.NewService(paths, settings, tokens, tasks)
	svc := NewService(paths, settings, tokens, database, tasks, envSvc)
	return svc, paths, settings, database, tasks, cacheDir
}

func makeFakeValidModelDir(t *testing.T, dir, modelType string, quantBits int, includeTokenizer bool) {
	t.Helper()
	mustMkdirAll(t, dir)
	cfg := map[string]any{"model_type": modelType}
	if quantBits > 0 {
		cfg["quantization"] = map[string]any{"bits": quantBits}
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	mustWriteFile(t, filepath.Join(dir, "config.json"), raw)
	mustWriteFile(t, filepath.Join(dir, "model.safetensors"), make([]byte, 1024))
	if includeTokenizer {
		mustWriteFile(t, filepath.Join(dir, "tokenizer.json"), []byte(`{}`))
	}
}

func TestPresets_NonEmptyChineseMetadata(t *testing.T) {
	svc, _, _, _, _, _ := newTestFixture(t)
	presets := svc.Presets()
	if len(presets) == 0 {
		t.Fatal("expected non-empty presets")
	}
	for _, p := range presets {
		if !strings.HasPrefix(p.RepoID, "mlx-community/") {
			t.Errorf("expected mlx-community repo_id, got %q", p.RepoID)
		}
		if p.Title == "" || p.MinMemGB <= 0 || p.Description == "" {
			t.Errorf("incomplete preset metadata: %+v", p)
		}
	}
}

func TestImportLocal_ValidationAndSuccess(t *testing.T) {
	svc, _, _, _, _, _ := newTestFixture(t)

	// 1) 缺 config.json
	noCfg := filepath.Join(t.TempDir(), "no-cfg")
	mustMkdirAll(t, noCfg)
	mustWriteFile(t, filepath.Join(noCfg, "model.safetensors"), make([]byte, 128))
	mustWriteFile(t, filepath.Join(noCfg, "tokenizer.json"), []byte(`{}`))
	if _, err := svc.ImportLocal(noCfg, "bad1"); err == nil {
		t.Fatal("expected ImportLocal to fail when config.json is missing")
	}

	// 2) 缺 tokenizer
	noTok := filepath.Join(t.TempDir(), "no-tok")
	makeFakeValidModelDir(t, noTok, "qwen2", 4, false)
	if _, err := svc.ImportLocal(noTok, "bad2"); err == nil {
		t.Fatal("expected ImportLocal to fail when tokenizer is missing")
	}

	// 3) 缺 safetensors
	noWt := filepath.Join(t.TempDir(), "no-wt")
	mustMkdirAll(t, noWt)
	mustWriteFile(t, filepath.Join(noWt, "config.json"), []byte(`{"model_type":"qwen2"}`))
	mustWriteFile(t, filepath.Join(noWt, "tokenizer.json"), []byte(`{}`))
	if _, err := svc.ImportLocal(noWt, "bad3"); err == nil {
		t.Fatal("expected ImportLocal to fail when safetensors is missing")
	}

	// 4) 合法目录正常入库
	validDir := filepath.Join(t.TempDir(), "my-local-qwen")
	makeFakeValidModelDir(t, validDir, "qwen2", 4, true)
	rec, err := svc.ImportLocal(validDir, "local/my-qwen")
	if err != nil {
		t.Fatalf("expected valid ImportLocal to succeed, got: %v", err)
	}
	if rec.ID == "" || rec.RepoID != "local/my-qwen" || rec.Source != SourceManual {
		t.Fatalf("unexpected record: %+v", rec)
	}
	if rec.ModelType != "qwen2" || rec.QuantBits != 4 || rec.NativeGGUF {
		t.Fatalf("unexpected metadata: %+v", rec)
	}
	if rec.SizeBytes <= 0 {
		t.Fatalf("expected positive SizeBytes, got %d", rec.SizeBytes)
	}

	// 重复导入同一目录不应产生重复记录
	rec2, err := svc.ImportLocal(validDir, "local/my-qwen-renamed")
	if err != nil {
		t.Fatalf("re-import failed: %v", err)
	}
	if rec2.ID != rec.ID {
		t.Fatalf("expected re-import to reuse ID %q, got %q", rec.ID, rec2.ID)
	}
}

func TestScanAndList_NoDuplicatesAndMergesManualEntries(t *testing.T) {
	svc, _, _, database, _, cacheDir := newTestFixture(t)

	// 构造一个 HF 缓存模型
	hfSnap := filepath.Join(cacheDir, "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit", "snapshots", "abc")
	makeFakeValidModelDir(t, hfSnap, "qwen2", 4, true)

	// 构造一个手动导入模型
	manualDir := filepath.Join(t.TempDir(), "manual-llama")
	makeFakeValidModelDir(t, manualDir, "llama", 0, true)
	if _, err := svc.ImportLocal(manualDir, "custom/llama"); err != nil {
		t.Fatalf("ImportLocal: %v", err)
	}

	// 构造一个数据库中的 fused 模型
	fusedDir := filepath.Join(t.TempDir(), "fused-model")
	makeFakeValidModelDir(t, fusedDir, "mistral", 0, true)
	if _, err := database.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		"fused-1", "fused/mistral", fusedDir, "mistral", 0, 1024, SourceFused, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert fused model: %v", err)
	}

	list1, err := svc.ScanAndList(context.Background())
	if err != nil {
		t.Fatalf("first ScanAndList: %v", err)
	}
	if len(list1) != 3 {
		t.Fatalf("expected 3 models on first scan, got %d: %+v", len(list1), list1)
	}

	list2, err := svc.ScanAndList(context.Background())
	if err != nil {
		t.Fatalf("second ScanAndList: %v", err)
	}
	if len(list2) != 3 {
		t.Fatalf("expected 3 models on repeated scan (no duplicates), got %d: %+v", len(list2), list2)
	}

	var count int
	if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM models`).Scan(&count); err != nil {
		t.Fatalf("count models: %v", err)
	}
	if count != 3 {
		t.Fatalf("expected 3 rows in sqlite models table, got %d", count)
	}
}

func TestDelete_ReportsAffectedAdaptersAndDeletesFilesOptionally(t *testing.T) {
	svc, _, _, database, _, _ := newTestFixture(t)

	modelDir := filepath.Join(t.TempDir(), "delete-me")
	makeFakeValidModelDir(t, modelDir, "qwen2", 4, true)
	rec, err := svc.ImportLocal(modelDir, "custom/delete-me")
	if err != nil {
		t.Fatalf("ImportLocal: %v", err)
	}

	// 关联两个 adapters
	for i, id := range []string{"ad-1", "ad-2"} {
		if _, err := database.SQL().Exec(
			`INSERT INTO adapters (id, name, base_model_id, adapter_path, created_at) VALUES (?, ?, ?, ?, ?)`,
			id, "adapter-"+id, rec.ID, filepath.Join(t.TempDir(), "ad", string(rune('a'+i))), time.Now().Unix(),
		); err != nil {
			t.Fatalf("insert adapter %s: %v", id, err)
		}
	}

	affected, err := svc.Delete(rec.ID, false)
	if err != nil {
		t.Fatalf("Delete(deleteFiles=false): %v", err)
	}
	if affected != 2 {
		t.Fatalf("affectedAdapters = %d, want 2", affected)
	}
	if _, err := os.Stat(modelDir); err != nil {
		t.Fatalf("expected modelDir to remain when deleteFiles=false, got: %v", err)
	}

	// 验证 deleteFiles=true 会删除本地目录
	modelDir2 := filepath.Join(t.TempDir(), "delete-me-files")
	makeFakeValidModelDir(t, modelDir2, "qwen2", 4, true)
	rec2, err := svc.ImportLocal(modelDir2, "custom/delete-me-2")
	if err != nil {
		t.Fatalf("ImportLocal 2: %v", err)
	}
	if _, err := svc.Delete(rec2.ID, true); err != nil {
		t.Fatalf("Delete(deleteFiles=true): %v", err)
	}
	if _, err := os.Stat(modelDir2); !os.IsNotExist(err) {
		t.Fatalf("expected modelDir2 to be deleted when deleteFiles=true, err=%v", err)
	}
}

func TestStartDownload_DiskPrecheckAndCancelAndScan(t *testing.T) {
	svc, paths, _, _, tasks, cacheDir := newTestFixture(t)
	// 创建占位的 MLX python 与 hf_helper.py 路径以满足前置检查
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}
	mustWriteFile(t, filepath.Join(paths.ScriptsDir, "hf_helper.py"), []byte("# stub\n"))

	// 1) 磁盘不足时应提前拒绝
	svc.readSysmonFn = func(diskPath string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 1024}, nil
	}
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":10485760}`)
		}
		return nil
	}
	if _, err := svc.StartDownload(context.Background(), "mlx-community/Qwen2.5-7B-Instruct-4bit"); err == nil {
		t.Fatal("expected StartDownload to fail when free disk < model size")
	}

	// 2) 磁盘充足时并发下载不占重任务锁，且完成后自动扫描入库
	svc.readSysmonFn = func(diskPath string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 100 * 1024 * 1024 * 1024}, nil
	}
	doneSnap := filepath.Join(cacheDir, "models--mlx-community--Tiny-Test-4bit", "snapshots", "rev-1")
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":2048}`)
			return nil
		}
		onLine("stdout", `{"event":"progress","downloaded":1024,"total":2048,"speed":1024}`)
		makeFakeValidModelDir(t, doneSnap, "qwen2", 4, true)
		onLine("stdout", `{"event":"done","path":"`+doneSnap+`"}`)
		return nil
	}

	// 先占住重任务锁，验证下载仍可启动
	heavyID, err := tasks.AcquireHeavy(task.KindTrain, "mock train", func() {})
	if err != nil {
		t.Fatalf("AcquireHeavy: %v", err)
	}
	defer tasks.ReleaseHeavy(heavyID)

	taskID, err := svc.StartDownload(context.Background(), "mlx-community/Tiny-Test-4bit")
	if err != nil {
		t.Fatalf("StartDownload should succeed even when heavy lock is held: %v", err)
	}

	// 等待轻任务结束并完成自动扫描
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		list, err := svc.ScanAndList(context.Background())
		if err == nil && len(list) == 1 && list[0].RepoID == "mlx-community/Tiny-Test-4bit" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	list, err := svc.ScanAndList(context.Background())
	if err != nil || len(list) != 1 || list[0].RepoID != "mlx-community/Tiny-Test-4bit" {
		t.Fatalf("expected downloaded model to be auto-scanned (task=%s), got list=%+v err=%v", taskID, list, err)
	}

	// 3) 支持 CancelDownload 取消运行中下载
	started := make(chan struct{})
	canceled := make(chan struct{})
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":2048}`)
			return nil
		}
		close(started)
		<-ctx.Done()
		close(canceled)
		return ctx.Err()
	}
	cancelTaskID, err := svc.StartDownload(context.Background(), "mlx-community/Cancel-Test-4bit")
	if err != nil {
		t.Fatalf("StartDownload for cancel: %v", err)
	}
	<-started
	if err := svc.CancelDownload(cancelTaskID); err != nil {
		t.Fatalf("CancelDownload: %v", err)
	}
	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("expected download context to be canceled")
	}
}

func TestStartConvert_HeavyLockArgsAndRegister(t *testing.T) {
	svc, paths, _, _, tasks, _ := newTestFixture(t)
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}

	srcDir := filepath.Join(t.TempDir(), "hf-src")
	dstDir := filepath.Join(t.TempDir(), "mlx-dst")
	makeFakeValidModelDir(t, srcDir, "qwen2", 0, true)

	var gotArgs []string
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		gotArgs = append([]string(nil), spec.Args...)
		makeFakeValidModelDir(t, dstDir, "qwen2", 4, true)
		return nil
	}

	taskID, err := svc.StartConvert(context.Background(), ConvertRequest{
		SourcePath: srcDir,
		OutputDir:  dstDir,
		Quantize:   true,
		QBits:      4,
		RepoID:     "converted/qwen2-4bit",
	})
	if err != nil {
		t.Fatalf("StartConvert: %v", err)
	}
	if taskID == "" {
		t.Fatal("expected non-empty taskID")
	}

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if tasks.Active() == nil {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if tasks.Active() != nil {
		t.Fatal("expected heavy lock to be released after convert finishes")
	}

	joined := strings.Join(gotArgs, " ")
	for _, want := range []string{"-m mlx_lm.convert", "--hf-path " + srcDir, "--mlx-path " + dstDir, "-q", "--q-bits 4"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("convert args %q missing %q", joined, want)
		}
	}

	list, err := svc.ScanAndList(context.Background())
	if err != nil {
		t.Fatalf("ScanAndList: %v", err)
	}
	if len(list) != 1 || list[0].Source != SourceConverted || list[0].RepoID != "converted/qwen2-4bit" || list[0].QuantBits != 4 {
		t.Fatalf("expected converted model registered, got %+v", list)
	}
}
