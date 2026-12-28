package model

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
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

func TestScanAndList_FiltersStaleHFCacheWithoutDeletingSQLiteRow(t *testing.T) {
	svc, _, _, database, _, cacheDir := newTestFixture(t)

	// 准备一个会消失的 hf_cache 模型和一个常驻的 manual 模型
	hfRepoDir := filepath.Join(cacheDir, "models--mlx-community--Ephemeral-4bit")
	hfSnapDir := filepath.Join(hfRepoDir, "snapshots", "rev-1")
	makeFakeValidModelDir(t, hfSnapDir, "qwen2", 4, true)

	manualDir := filepath.Join(t.TempDir(), "persistent-manual")
	makeFakeValidModelDir(t, manualDir, "llama", 0, true)
	if _, err := svc.ImportLocal(manualDir, "custom/persistent"); err != nil {
		t.Fatalf("ImportLocal: %v", err)
	}

	firstList, err := svc.ScanAndList(context.Background())
	if err != nil {
		t.Fatalf("first ScanAndList: %v", err)
	}
	if len(firstList) != 2 {
		t.Fatalf("expected 2 models initially, got %d: %+v", len(firstList), firstList)
	}

	var hfID string
	for _, m := range firstList {
		if m.Source == SourceHFCache {
			hfID = m.ID
		}
	}
	if hfID == "" {
		t.Fatal("expected hf_cache model ID")
	}
	// 关联一条 adapter，验证外键不会被 ON DELETE SET NULL 清空
	if _, err := database.SQL().Exec(
		`INSERT INTO adapters (id, name, base_model_id, adapter_path, created_at) VALUES (?, ?, ?, ?, ?)`,
		"ad-stale-check", "adapter-1", hfID, filepath.Join(t.TempDir(), "ad1"), time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert adapter: %v", err)
	}

	// 模拟外接盘拔出 / 缓存目录被移除
	if err := os.RemoveAll(hfRepoDir); err != nil {
		t.Fatalf("remove hfRepoDir: %v", err)
	}

	secondList, err := svc.ScanAndList(context.Background())
	if err != nil {
		t.Fatalf("second ScanAndList: %v", err)
	}
	if len(secondList) != 1 || secondList[0].Source != SourceManual {
		t.Fatalf("expected stale hf_cache model filtered out while keeping manual row, got %+v", secondList)
	}

	// SQLite 中的 hf_cache 记录与 adapter 外键必须保持完整
	var modelCount int
	if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM models WHERE id = ?`, hfID).Scan(&modelCount); err != nil {
		t.Fatalf("query stale model row: %v", err)
	}
	if modelCount != 1 {
		t.Fatalf("expected stale hf_cache row to remain in SQLite, count=%d", modelCount)
	}
	var linkedModelID string
	if err := database.SQL().QueryRow(`SELECT base_model_id FROM adapters WHERE id = ?`, "ad-stale-check").Scan(&linkedModelID); err != nil {
		t.Fatalf("query adapter base_model_id: %v", err)
	}
	if linkedModelID != hfID {
		t.Fatalf("expected adapter base_model_id to stay %q, got %q", hfID, linkedModelID)
	}
}

func TestDelete_HFCacheSingleVsMultiSnapshot(t *testing.T) {
	svc, _, _, _, _, cacheDir := newTestFixture(t)

	// 1) 单快照 HF 缓存模型：deleteFiles=true 应删除整个 models--* 目录（回收 blobs/）
	singleRepoDir := filepath.Join(cacheDir, "models--org--single-snap")
	singleBlobsDir := filepath.Join(singleRepoDir, "blobs")
	singleSnapDir := filepath.Join(singleRepoDir, "snapshots", "rev-1")
	makeFakeValidModelDir(t, singleSnapDir, "qwen2", 4, true)
	mustMkdirAll(t, singleBlobsDir)
	mustWriteFile(t, filepath.Join(singleBlobsDir, "blob-1"), make([]byte, 512))

	list1, err := svc.ScanAndList(context.Background())
	if err != nil || len(list1) != 1 {
		t.Fatalf("expected 1 single-snap model, got list=%+v err=%v", list1, err)
	}
	if _, err := svc.Delete(list1[0].ID, true); err != nil {
		t.Fatalf("Delete single-snap hf_cache: %v", err)
	}
	if _, err := os.Stat(singleRepoDir); !os.IsNotExist(err) {
		t.Fatalf("expected entire models--* dir removed for single snapshot, err=%v", err)
	}

	// 2) 多快照 HF 缓存模型：deleteFiles=true 仅删除当前快照，保留 models--* 与 blobs/
	multiRepoDir := filepath.Join(cacheDir, "models--org--multi-snap")
	multiBlobsDir := filepath.Join(multiRepoDir, "blobs")
	multiSnap1 := filepath.Join(multiRepoDir, "snapshots", "rev-1")
	multiSnap2 := filepath.Join(multiRepoDir, "snapshots", "rev-2")
	makeFakeValidModelDir(t, multiSnap1, "qwen2", 4, true)
	makeFakeValidModelDir(t, multiSnap2, "qwen2", 4, true)
	mustMkdirAll(t, multiBlobsDir)
	mustWriteFile(t, filepath.Join(multiBlobsDir, "blob-shared"), make([]byte, 512))
	mustMkdirAll(t, filepath.Join(multiRepoDir, "refs"))
	mustWriteFile(t, filepath.Join(multiRepoDir, "refs", "main"), []byte("rev-1\n"))

	list2, err := svc.ScanAndList(context.Background())
	if err != nil || len(list2) != 1 {
		t.Fatalf("expected 1 multi-snap model, got list=%+v err=%v", list2, err)
	}
	if list2[0].LocalPath != multiSnap1 {
		t.Fatalf("expected refs/main snapshot %q, got %q", multiSnap1, list2[0].LocalPath)
	}
	if _, err := svc.Delete(list2[0].ID, true); err != nil {
		t.Fatalf("Delete multi-snap hf_cache: %v", err)
	}
	if _, err := os.Stat(multiSnap1); !os.IsNotExist(err) {
		t.Fatalf("expected deleted snapshot %q removed, err=%v", multiSnap1, err)
	}
	if _, err := os.Stat(multiSnap2); err != nil {
		t.Fatalf("expected sibling snapshot %q preserved, err=%v", multiSnap2, err)
	}
	if _, err := os.Stat(multiBlobsDir); err != nil {
		t.Fatalf("expected blobs dir %q preserved for sibling snapshot, err=%v", multiBlobsDir, err)
	}
}

func TestStartDownload_InsufficientDiskCodeAndResumeSubtractsExistingBlobs(t *testing.T) {
	svc, paths, _, _, _, cacheDir := newTestFixture(t)
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}
	mustWriteFile(t, filepath.Join(paths.ScriptsDir, "hf_helper.py"), []byte("# stub\n"))

	repoID := "mlx-community/Resume-Test-4bit"
	// 总大小 10000 字节，可用空间 4000 字节：无已有 blobs 时应报 insufficient_disk
	svc.readSysmonFn = func(diskPath string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 4000}, nil
	}
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":10000}`)
			return nil
		}
		return nil
	}

	_, err := svc.StartDownload(context.Background(), repoID)
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || appErr.Code != "insufficient_disk" {
		t.Fatalf("expected insufficient_disk AppError, got %T: %v", err, err)
	}

	// 写入 7500 字节已下载 blob（含 .incomplete），剩余仅需 2500 <= 4000，应允许续传
	blobsDir := filepath.Join(cacheDir, "models--mlx-community--Resume-Test-4bit", "blobs")
	mustMkdirAll(t, blobsDir)
	mustWriteFile(t, filepath.Join(blobsDir, "sha-partial.incomplete"), make([]byte, 7500))

	if got := estimateRemainingDownloadBytes(cacheDir, repoID, 10000); got != 2500 {
		t.Fatalf("estimateRemainingDownloadBytes = %d, want 2500", got)
	}
	if got := estimateRemainingDownloadBytes(cacheDir, repoID, 5000); got != 0 {
		t.Fatalf("estimateRemainingDownloadBytes clamp = %d, want 0", got)
	}

	done := make(chan struct{})
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":10000}`)
			return nil
		}
		close(done)
		return nil
	}
	taskID, err := svc.StartDownload(context.Background(), repoID)
	if err != nil {
		t.Fatalf("expected resumed StartDownload to pass disk check after subtracting blobs, got: %v", err)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for resumed download runner")
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		svc.dlMu.Lock()
		_, running := svc.dlCancels[taskID]
		svc.dlMu.Unlock()
		if !running {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestStartConvert_ConflictAndInvalidQBits(t *testing.T) {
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

	// 1) 非法 QBits 应在占锁前拒绝
	if _, err := svc.StartConvert(context.Background(), ConvertRequest{
		SourcePath: srcDir,
		OutputDir:  dstDir,
		Quantize:   true,
		QBits:      7,
	}); err == nil {
		t.Fatal("expected StartConvert to reject invalid QBits=7")
	}
	if tasks.Active() != nil {
		t.Fatal("heavy lock must not be acquired on invalid QBits")
	}

	// 2) 已有重任务运行时应返回 *task.ConflictError
	activeID, err := tasks.AcquireHeavy(task.KindTrain, "active train", func() {})
	if err != nil {
		t.Fatalf("AcquireHeavy: %v", err)
	}
	defer tasks.ReleaseHeavy(activeID)

	_, err = svc.StartConvert(context.Background(), ConvertRequest{
		SourcePath: srcDir,
		OutputDir:  dstDir,
		Quantize:   true,
		QBits:      4,
	})
	var conflictErr *task.ConflictError
	if !errors.As(err, &conflictErr) {
		t.Fatalf("expected *task.ConflictError when heavy lock is busy, got %T: %v", err, err)
	}
}

func TestDelete_RejectsProtectedPaths(t *testing.T) {
	svc, paths, _, database, _, _ := newTestFixture(t)
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	protectedPaths := []string{
		"/",
		home,
		filepath.Dir(home),
		paths.AppSupportDir,
		filepath.Dir(paths.AppSupportDir),
		paths.DefaultArtifactsDir,
	}
	for i, p := range protectedPaths {
		id := "protected-model-" + string(rune('a'+i))
		if _, err := database.SQL().Exec(
			`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
			 VALUES (?, ?, ?, 'qwen2', 4, 1, 'manual', ?)`,
			id, "org/protected", p, time.Now().Unix(),
		); err != nil {
			t.Fatalf("insert protected model %q: %v", p, err)
		}
		_, err := svc.Delete(id, true)
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) {
			t.Fatalf("expected errorsx.AppError rejecting protected delete of %q, got %T: %v", p, err, err)
		}
		var count int
		if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM models WHERE id = ?`, id).Scan(&count); err != nil {
			t.Fatal(err)
		}
		if count != 1 {
			t.Fatalf("expected model row %q preserved when deletion rejected", id)
		}
	}
}

func TestSearchHFPage_EmptyDefaultsAndPagination(t *testing.T) {
	svc, paths, _, _, _, _ := newTestFixture(t)
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatal(err)
	}
	svc.runtimePythonFn = func() string { return pyPath }

	var capturedArgs []string
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		capturedArgs = append([]string(nil), spec.Args...)
		onLine("stdout", `{"event":"done","items":[{"repo_id":"mlx-community/Qwen3-8B-4bit","author":"mlx-community","downloads":100,"likes":10}],"has_more":true}`)
		return nil
	}

	// 1. macOS 空搜索默认浏览 mlx-community 文本生成模型，第 2 页 offset=20
	svc.backendFn = func() string { return "mlx" }
	page, err := svc.SearchHFPage(context.Background(), "   ", 2, 20)
	if err != nil {
		t.Fatalf("SearchHFPage mlx empty failed: %v", err)
	}
	if page.Page != 2 || page.PageSize != 20 || !page.HasMore || len(page.Items) != 1 {
		t.Fatalf("unexpected mlx page: %+v", page)
	}
	joined := strings.Join(capturedArgs, " ")
	for _, want := range []string{"--author mlx-community", "--filter text-generation", "--offset 20", "--limit 20"} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected args %q to contain %q", joined, want)
		}
	}

	// 2. Windows torch 空搜索默认过滤 text-generation，不限制 author
	svc.backendFn = func() string { return "torch" }
	_, err = svc.SearchHFPage(context.Background(), "", 1, 10)
	if err != nil {
		t.Fatalf("SearchHFPage torch empty failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	if strings.Contains(joined, "--author") || !strings.Contains(joined, "--filter text-generation") || !strings.Contains(joined, "--offset 0") {
		t.Errorf("unexpected torch empty args: %q", joined)
	}

	// 3. 有关键词时不限制 author/filter，支持全局搜索
	svc.backendFn = func() string { return "mlx" }
	_, err = svc.SearchHFPage(context.Background(), "DeepSeek", 1, 20)
	if err != nil {
		t.Fatalf("SearchHFPage keyword failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	if strings.Contains(joined, "--author") || strings.Contains(joined, "--filter") || !strings.Contains(joined, "--query DeepSeek") {
		t.Errorf("unexpected keyword args: %q", joined)
	}
}

func TestSearchHFPageFiltered_CategoryAndParamRange(t *testing.T) {
	svc, paths, _, _, _, _ := newTestFixture(t)
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatal(err)
	}
	svc.runtimePythonFn = func() string { return pyPath }

	var capturedArgs []string
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		capturedArgs = append([]string(nil), spec.Args...)
		onLine("stdout", `{"event":"done","items":[],"has_more":false}`)
		return nil
	}
	svc.backendFn = func() string { return "mlx" }

	// 1. 非语言类别（如 ASR）即使空关键词也不得锁死 mlx-community，且透传参数量上下限
	_, err := svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category:  "automatic-speech-recognition",
		MinParams: 1_000_000_001,
		MaxParams: 4_000_000_000,
		Page:      1,
		PageSize:  20,
	})
	if err != nil {
		t.Fatalf("SearchHFPageFiltered ASR failed: %v", err)
	}
	joined := strings.Join(capturedArgs, " ")
	if strings.Contains(joined, "--author") {
		t.Errorf("non-LLM category must not lock --author mlx-community: %q", joined)
	}
	for _, want := range []string{
		"--filter automatic-speech-recognition",
		"--min-params 1000000001",
		"--max-params 4000000000",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected args %q to contain %q", joined, want)
		}
	}

	// 2. category="all" 不传 --filter 或 --author
	_, err = svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category:  "all",
		MaxParams: 1_000_000_000,
		Page:      1,
		PageSize:  15,
	})
	if err != nil {
		t.Fatalf("SearchHFPageFiltered all failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	if strings.Contains(joined, "--author") || strings.Contains(joined, "--filter") || !strings.Contains(joined, "--max-params 1000000000") {
		t.Errorf("unexpected all-category args: %q", joined)
	}

	// 3. macOS 空关键词 + text-generation 仍默认浏览 mlx-community
	_, err = svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category: "text-generation",
		Page:     1,
		PageSize: 20,
	})
	if err != nil {
		t.Fatalf("SearchHFPageFiltered mlx text-gen failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	if !strings.Contains(joined, "--author mlx-community") || !strings.Contains(joined, "--filter text-generation") {
		t.Errorf("expected mlx-community + text-generation, got %q", joined)
	}

	// 4. 下载体积范围（MinBytes/MaxBytes）与参数量可组合透传
	const twoGiB int64 = 2 * 1024 * 1024 * 1024
	const sixGiB int64 = 6 * 1024 * 1024 * 1024
	_, err = svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category:  "text-generation",
		MinParams: 1_000_000_001,
		MaxParams: 4_000_000_000,
		MinBytes:  twoGiB + 1,
		MaxBytes:  sixGiB,
		Page:      1,
		PageSize:  20,
	})
	if err != nil {
		t.Fatalf("SearchHFPageFiltered bytes range failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	for _, want := range []string{
		"--min-params 1000000001",
		"--max-params 4000000000",
		"--min-bytes 2147483649",
		"--max-bytes 6442450944",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected args %q to contain %q", joined, want)
		}
	}

	// 5. OnlyUsable 透传 --only-usable 与当前 backend
	svc.backendFn = func() string { return "torch" }
	_, err = svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category:   "automatic-speech-recognition",
		OnlyUsable: true,
		Page:       1,
		PageSize:   20,
	})
	if err != nil {
		t.Fatalf("SearchHFPageFiltered only_usable failed: %v", err)
	}
	joined = strings.Join(capturedArgs, " ")
	for _, want := range []string{"--only-usable", "--backend torch"} {
		if !strings.Contains(joined, want) {
			t.Errorf("expected args %q to contain %q", joined, want)
		}
	}

	// 6. 推荐预设包含 ASR 与 TTS 可直用模型
	for _, b := range []string{"mlx", "torch"} {
		var hasASR, hasTTS bool
		for _, p := range PresetsForBackend(b) {
			if p.Capability == CapabilityASR {
				hasASR = true
			}
			if p.Capability == CapabilityTTS {
				hasTTS = true
			}
		}
		if !hasASR || !hasTTS {
			t.Errorf("backend=%s presets should include ASR and TTS (hasASR=%v hasTTS=%v)", b, hasASR, hasTTS)
		}
	}
}

func TestStartDownload_CapsProgressAt99AndShowsVerifyHintBeforeFinalize(t *testing.T) {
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

	var (
		mu     sync.Mutex
		events []task.Event
	)
	tasks := task.NewManager(func(ev task.Event) {
		if ev.Type == task.EventProgress && ev.Kind == task.KindDownload {
			mu.Lock()
			events = append(events, ev)
			mu.Unlock()
		}
	})
	envSvc := env.NewService(paths, settings, tokens, tasks)
	svc := NewService(paths, settings, tokens, database, tasks, envSvc)

	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}
	mustWriteFile(t, filepath.Join(paths.ScriptsDir, "hf_helper.py"), []byte("# stub\n"))
	svc.readSysmonFn = func(diskPath string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 100 * 1024 * 1024 * 1024}, nil
	}

	releaseFinalize := make(chan struct{})
	doneSnap := filepath.Join(cacheDir, "models--org--cap99", "snapshots", "rev-1")
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":1000}`)
			return nil
		}
		onLine("stdout", `{"event":"progress","downloaded":1000,"total":1000,"speed":500}`)
		onLine("stdout", `{"event":"done","path":"`+doneSnap+`"}`)
		<-releaseFinalize
		makeFakeValidModelDir(t, doneSnap, "qwen2", 0, true)
		return nil
	}

	taskID, err := svc.StartDownload(context.Background(), "org/cap99")
	if err != nil {
		t.Fatalf("StartDownload: %v", err)
	}

	// 等待收到至少 2 条 progress（满字节 + done 事件），此时子进程尚未退出。
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(events)
		mu.Unlock()
		if n >= 2 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	mu.Lock()
	snapshot := append([]task.Event(nil), events...)
	mu.Unlock()
	if len(snapshot) < 2 {
		close(releaseFinalize)
		t.Fatalf("expected >= 2 progress events before exit, got %d: %+v", len(snapshot), snapshot)
	}
	for i, ev := range snapshot {
		p, ok := ev.Payload.(task.ProgressPayload)
		if !ok {
			close(releaseFinalize)
			t.Fatalf("unexpected payload type at %d: %T", i, ev.Payload)
		}
		if p.Progress >= 1.0 {
			close(releaseFinalize)
			t.Fatalf("progress event %d prematurely hit >=1.0 before finalize: %+v", i, p)
		}
		if !strings.Contains(p.Message, "校验/落盘") {
			close(releaseFinalize)
			t.Fatalf("progress event %d expected '校验/落盘' hint, got %q", i, p.Message)
		}
	}

	close(releaseFinalize)
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		svc.dlMu.Lock()
		_, running := svc.dlCancels[taskID]
		svc.dlMu.Unlock()
		if !running {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	mu.Lock()
	lastEv := events[len(events)-1]
	mu.Unlock()
	last, ok := lastEv.Payload.(task.ProgressPayload)
	if !ok || last.Progress != 1.0 || !strings.Contains(last.Message, "下载完成并已加入模型库") {
		t.Fatalf("expected final event 1.0 + joined message, got %+v", lastEv.Payload)
	}
}

func TestStartDownload_SurfacesSkippedReasonWhenModelUnrecognized(t *testing.T) {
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

	var (
		mu              sync.Mutex
		lastProgress    task.ProgressPayload
		callbackSkipped []ScanSkippedItem
	)
	tasks := task.NewManager(func(ev task.Event) {
		if ev.Type == task.EventProgress && ev.Kind == task.KindDownload {
			if p, ok := ev.Payload.(task.ProgressPayload); ok {
				mu.Lock()
				lastProgress = p
				mu.Unlock()
			}
		}
	})
	envSvc := env.NewService(paths, settings, tokens, tasks)
	svc := NewService(paths, settings, tokens, database, tasks, envSvc)

	svc.SetOnScanSkipped(func(items []ScanSkippedItem) {
		mu.Lock()
		callbackSkipped = append([]ScanSkippedItem(nil), items...)
		mu.Unlock()
	})

	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}
	mustWriteFile(t, filepath.Join(paths.ScriptsDir, "hf_helper.py"), []byte("# stub\n"))
	svc.readSysmonFn = func(diskPath string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 100 * 1024 * 1024 * 1024}, nil
	}

	ggufSnap := filepath.Join(cacheDir, "models--bartowski--Only-GGUF", "snapshots", "rev-1")
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if len(spec.Args) >= 2 && spec.Args[1] == "info" {
			onLine("stdout", `{"event":"done","total_bytes":1000}`)
			return nil
		}
		mustMkdirAll(t, ggufSnap)
		mustWriteFile(t, filepath.Join(ggufSnap, "model-q4.gguf"), make([]byte, 1024))
		onLine("stdout", `{"event":"done","path":"`+ggufSnap+`"}`)
		return nil
	}

	taskID, err := svc.StartDownload(context.Background(), "bartowski/Only-GGUF")
	if err != nil {
		t.Fatalf("StartDownload: %v", err)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		svc.dlMu.Lock()
		_, running := svc.dlCancels[taskID]
		svc.dlMu.Unlock()
		if !running {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	mu.Lock()
	gotLast := lastProgress
	gotCB := append([]ScanSkippedItem(nil), callbackSkipped...)
	mu.Unlock()
	if !strings.Contains(gotLast.Message, "未加入本地模型库") || !strings.Contains(gotLast.Message, "GGUF") {
		t.Fatalf("expected final message to explain skipped GGUF model, got %+v", gotLast)
	}
	if len(gotCB) != 1 || gotCB[0].RepoID != "bartowski/Only-GGUF" {
		t.Fatalf("expected onScanSkipped callback to contain bartowski/Only-GGUF, got %+v", gotCB)
	}
	if got := svc.LastScanSkipped(); len(got) != 1 || got[0].RepoID != "bartowski/Only-GGUF" {
		t.Fatalf("expected LastScanSkipped to return bartowski/Only-GGUF, got %+v", got)
	}
	var joinedLogs strings.Builder
	for _, line := range tasks.Logs(taskID) {
		joinedLogs.WriteString(line.Line)
		joinedLogs.WriteByte('\n')
	}
	if !strings.Contains(joinedLogs.String(), "GGUF") || !strings.Contains(joinedLogs.String(), "扫描跳过") {
		t.Fatalf("expected task logs to include skip reason, got:\n%s", joinedLogs.String())
	}
}

func TestSearchHFPageFiltered_TimesOutWithActionableError(t *testing.T) {
	svc, paths, settings, _, _, _ := newTestFixture(t)
	cfg, err := settings.Load()
	if err != nil {
		t.Fatalf("settings.Load: %v", err)
	}
	cfg.HFEndpoint = "https://hf-mirror.com"
	if err := settings.Save(cfg); err != nil {
		t.Fatalf("settings.Save: %v", err)
	}

	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	mustMkdirAll(t, filepath.Dir(pyPath))
	mustWriteFile(t, pyPath, []byte("#!/bin/sh\n"))
	if err := os.Chmod(pyPath, 0o755); err != nil {
		t.Fatalf("chmod python: %v", err)
	}
	mustWriteFile(t, filepath.Join(paths.ScriptsDir, "hf_helper.py"), []byte("# stub\n"))

	svc.searchTimeout = 80 * time.Millisecond
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		<-ctx.Done()
		return ctx.Err()
	}

	_, err = svc.SearchHFPageFiltered(context.Background(), HFSearchOptions{
		Category:   "text-generation",
		OnlyUsable: true,
		Page:       1,
		PageSize:   20,
	})
	if err == nil {
		t.Fatal("expected timeout error, got nil")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if appErr.Code != errorsx.CodeNetworkTimeout {
		t.Fatalf("code = %q, want %q (msg=%q)", appErr.Code, errorsx.CodeNetworkTimeout, appErr.UserMessage)
	}
	if !strings.Contains(appErr.UserMessage, "hf-mirror.com") {
		t.Fatalf("expected endpoint in timeout message, got %q", appErr.UserMessage)
	}
}
