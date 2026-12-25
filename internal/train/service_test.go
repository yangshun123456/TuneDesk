package train

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"gopkg.in/yaml.v3"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

type testEnv struct {
	paths    config.Paths
	settings *config.Store
	database *db.DB
	tasks    *task.Manager
	envSvc   *env.Service
	svc      *Service
	modelID  string
	dataID   string
}

func setupTestEnv(t *testing.T) *testEnv {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs: %v", err)
	}

	// 创建假的 MLX Python 可执行文件。
	pyPath := filepath.Join(paths.MLXVenvDir, "bin", "python")
	if err := os.MkdirAll(filepath.Dir(pyPath), 0o755); err != nil {
		t.Fatalf("mkdir python dir: %v", err)
	}
	if err := os.WriteFile(pyPath, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatalf("write fake python: %v", err)
	}

	settings := config.NewStore(paths)
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })

	tasks := task.NewManager(nil)
	envSvc := env.NewService(paths, settings, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), tasks)
	svc := NewService(paths, settings, database, tasks, envSvc)

	modelDir := filepath.Join(home, "models", "qwen-7b-4bit")
	dataDir := filepath.Join(paths.DatasetsDir(""), "ds1")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatalf("mkdir modelDir: %v", err)
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatalf("mkdir dataDir: %v", err)
	}

	now := time.Now().Unix()
	if _, err := database.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		"model-1", "mlx-community/Qwen2.5-7B-Instruct-4bit", modelDir, "qwen2", 4, model7B4BitBytes, "hf_cache", now,
	); err != nil {
		t.Fatalf("insert model: %v", err)
	}
	if _, err := database.SQL().Exec(
		`INSERT INTO datasets (id, name, dir_path, format_type, train_count, valid_count, test_count, pending_count, status, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"ds-1", "测试数据集", dataDir, "messages", 100, 10, 0, 0, "ready", now,
	); err != nil {
		t.Fatalf("insert dataset: %v", err)
	}

	return &testEnv{
		paths:    paths,
		settings: settings,
		database: database,
		tasks:    tasks,
		envSvc:   envSvc,
		svc:      svc,
		modelID:  "model-1",
		dataID:   "ds-1",
	}
}

func waitForRunStatus(t *testing.T, svc *Service, runID, wantStatus string) TrainingRunRecord {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		runs, err := svc.ListRuns()
		if err != nil {
			t.Fatalf("ListRuns: %v", err)
		}
		for _, r := range runs {
			if r.ID == runID && r.Status == wantStatus {
				return r
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	runs, _ := svc.ListRuns()
	t.Fatalf("timed out waiting for run %s status %q, current runs=%+v", runID, wantStatus, runs)
	return TrainingRunRecord{}
}

func waitForTaskIdle(t *testing.T, mgr *task.Manager) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if mgr.Active() == nil {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for heavy task lock release")
}

func baseRunConfig(modelID, dataID string) RunConfig {
	return RunConfig{
		Name:           "base-run",
		BaseModelID:    modelID,
		DatasetID:      dataID,
		Mode:           "qlora",
		Iters:          100,
		BatchSize:      1,
		LearningRate:   1e-5,
		MaxSeqLength:   1024,
		NumLayers:      16,
		LoRARank:       8,
		LoRAScale:      16.0,
		LoRADropout:    0.05,
		GradCheckpoint: true,
		MaskPrompt:     true,
		StepsPerReport: 10,
		StepsPerEval:   50,
		SaveEvery:      50,
		ValBatches:     10,
		Seed:           42,
	}
}

func TestStartMetricsAndAdapterRegistration(t *testing.T) {
	te := setupTestEnv(t)

	var (
		mu       sync.Mutex
		emitted  []MetricPoint
		seenYAML string
		seenArgs []string
	)
	te.svc.SetOnMetric(func(runID string, pt MetricPoint) {
		mu.Lock()
		emitted = append(emitted, pt)
		mu.Unlock()
	})
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		seenArgs = append([]string(nil), spec.Args...)
		if len(spec.Args) >= 5 && spec.Args[3] == "-c" {
			data, err := os.ReadFile(spec.Args[4])
			if err != nil {
				return err
			}
			seenYAML = string(data)
			var parsed map[string]any
			if err := yaml.Unmarshal(data, &parsed); err != nil {
				return err
			}
			adapterDir, _ := parsed["adapter_path"].(string)
			if err := os.WriteFile(filepath.Join(adapterDir, "0000050_adapters.safetensors"), []byte("ckpt50"), 0o644); err != nil {
				return err
			}
			if err := os.WriteFile(filepath.Join(adapterDir, "adapters.safetensors"), []byte("final"), 0o644); err != nil {
				return err
			}
		}
		onLine("stdout", "Loading model...")
		onLine("stdout", "Iter 10: Train loss 2.100, Learning Rate 1.000e-05, It/sec 0.500, Tokens/sec 120.0, Peak mem 9.50 GB")
		onLine("stdout", "Iter 50: Val loss 1.800, Val took 2.10s")
		onLine("stdout", "Iter 100: Train loss 1.400, Learning Rate 1.000e-05, It/sec 0.550, Tokens/sec 130.0, Peak mem 9.60 GB")
		return nil
	}

	runID, err := te.svc.Start(context.Background(), baseRunConfig(te.modelID, te.dataID))
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	rec := waitForRunStatus(t, te.svc, runID, StatusCompleted)
	waitForTaskIdle(t, te.tasks)

	if len(seenArgs) < 5 || seenArgs[0] != "-m" || seenArgs[1] != "mlx_lm" || seenArgs[2] != "lora" || seenArgs[3] != "-c" {
		t.Fatalf("unexpected args: %v", seenArgs)
	}
	if !strings.Contains(seenYAML, "fine_tune_type: lora") {
		t.Errorf("expected qlora mapped to fine_tune_type: lora in YAML:\n%s", seenYAML)
	}
	if rec.BestValLoss == nil || !almostEqual(*rec.BestValLoss, 1.800, 1e-6) {
		t.Errorf("BestValLoss=%v, want 1.800", rec.BestValLoss)
	}
	if rec.FinalTrainLoss == nil || !almostEqual(*rec.FinalTrainLoss, 1.400, 1e-6) {
		t.Errorf("FinalTrainLoss=%v, want 1.400", rec.FinalTrainLoss)
	}

	metrics, err := te.svc.GetMetrics(runID)
	if err != nil {
		t.Fatalf("GetMetrics: %v", err)
	}
	if len(metrics) != 3 {
		t.Fatalf("got %d metrics, want 3: %+v", len(metrics), metrics)
	}
	for i, m := range metrics {
		if m.TS <= 0 {
			t.Errorf("metrics[%d].TS = %d, want > 0", i, m.TS)
		}
	}
	mu.Lock()
	if len(emitted) != 3 {
		t.Errorf("onMetric called %d times, want 3", len(emitted))
	}
	for i, m := range emitted {
		if m.TS <= 0 {
			t.Errorf("emitted[%d].TS = %d, want > 0", i, m.TS)
		}
	}
	mu.Unlock()

	var adapterPath, bestCkpt string
	err = te.database.SQL().QueryRow(
		`SELECT adapter_path, best_checkpoint FROM adapters WHERE run_id = ?`,
		runID,
	).Scan(&adapterPath, &bestCkpt)
	if err != nil {
		t.Fatalf("expected adapter row registered for run %s: %v", runID, err)
	}
	if adapterPath != rec.AdapterDir {
		t.Errorf("adapter_path=%q, want %q", adapterPath, rec.AdapterDir)
	}
	if bestCkpt != "adapters.safetensors" {
		t.Errorf("best_checkpoint=%q, want adapters.safetensors", bestCkpt)
	}
}

func TestForkedResumeCreatesNewRunAndPreservesParentDir(t *testing.T) {
	te := setupTestEnv(t)

	// 创建父训练任务及其检查点文件。
	parentDir := filepath.Join(te.paths.RunsDir(""), "parent-run-1", "adapters")
	if err := os.MkdirAll(parentDir, 0o755); err != nil {
		t.Fatalf("mkdir parentDir: %v", err)
	}
	parentCkpt := filepath.Join(parentDir, "0000100_adapters.safetensors")
	originalBytes := []byte("original-parent-weights")
	if err := os.WriteFile(parentCkpt, originalBytes, 0o644); err != nil {
		t.Fatalf("write parent ckpt: %v", err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO training_runs (id, name, base_model_id, dataset_id, adapter_dir, config_yaml, mode, status, started_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"parent-run-1", "父训练", te.modelID, te.dataID, parentDir, "iters: 100\n", "qlora", StatusCompleted, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert parent run: %v", err)
	}

	var childYAML string
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		data, err := os.ReadFile(spec.Args[4])
		if err != nil {
			return err
		}
		childYAML = string(data)
		var parsed map[string]any
		if err := yaml.Unmarshal(data, &parsed); err != nil {
			return err
		}
		childAdapterDir, _ := parsed["adapter_path"].(string)
		return os.WriteFile(filepath.Join(childAdapterDir, "adapters.safetensors"), []byte("child-weights"), 0o644)
	}

	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.Name = "forked-run"
	cfg.ParentRunID = "parent-run-1"
	cfg.ParentCheckpoint = parentCkpt

	childID, err := te.svc.Start(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Start forked resume failed: %v", err)
	}
	if childID == "parent-run-1" {
		t.Fatalf("forked resume must allocate a brand-new runID")
	}

	childRec := waitForRunStatus(t, te.svc, childID, StatusCompleted)
	waitForTaskIdle(t, te.tasks)

	if childRec.AdapterDir == parentDir {
		t.Fatalf("forked resume must use a brand-new adapter_dir, got same as parent: %q", childRec.AdapterDir)
	}
	if childRec.ParentRunID != "parent-run-1" {
		t.Errorf("ParentRunID=%q, want parent-run-1", childRec.ParentRunID)
	}
	if childRec.ParentCheckpoint != parentCkpt {
		t.Errorf("ParentCheckpoint=%q, want %q", childRec.ParentCheckpoint, parentCkpt)
	}
	if !strings.Contains(childYAML, "resume_adapter_file:") || !strings.Contains(childYAML, parentCkpt) {
		t.Errorf("expected resume_adapter_file in child YAML:\n%s", childYAML)
	}

	// 验证父目录原检查点未被覆盖。
	afterBytes, err := os.ReadFile(parentCkpt)
	if err != nil {
		t.Fatalf("read parent ckpt after resume: %v", err)
	}
	if string(afterBytes) != string(originalBytes) {
		t.Fatalf("parent checkpoint was modified: got %q", string(afterBytes))
	}
	if _, err := os.Stat(filepath.Join(parentDir, "adapters.safetensors")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("parent adapter_dir must not receive child adapters.safetensors")
	}
}

func TestForkedResumeMissingCheckpointFails(t *testing.T) {
	te := setupTestEnv(t)
	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.ParentCheckpoint = filepath.Join(t.TempDir(), "does-not-exist.safetensors")

	if _, err := te.svc.Start(context.Background(), cfg); err == nil {
		t.Fatalf("expected error when ParentCheckpoint does not exist on disk")
	}
}

func TestFailureTranslatesErrorAndStopRegistersPartialCheckpoint(t *testing.T) {
	te := setupTestEnv(t)

	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		onLine("stderr", "[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)")
		return errors.New("exit status 1")
	}

	runID, err := te.svc.Start(context.Background(), baseRunConfig(te.modelID, te.dataID))
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	rec := waitForRunStatus(t, te.svc, runID, StatusFailed)
	waitForTaskIdle(t, te.tasks)

	wantMsg := errorsx.Translate("Insufficient Memory").UserMessage
	if rec.ErrorSummary != wantMsg {
		t.Errorf("ErrorSummary=%q, want %q", rec.ErrorSummary, wantMsg)
	}

	// 测试 Stop 路径并确认中间检查点自动登记入 adapters 表。
	started := make(chan struct{})
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		var parsed map[string]any
		raw, _ := os.ReadFile(spec.Args[4])
		_ = yaml.Unmarshal(raw, &parsed)
		adapterDir, _ := parsed["adapter_path"].(string)
		_ = os.WriteFile(filepath.Join(adapterDir, "0000020_adapters.safetensors"), []byte("partial"), 0o644)
		close(started)
		<-ctx.Done()
		return ctx.Err()
	}

	stopRunID, err := te.svc.Start(context.Background(), baseRunConfig(te.modelID, te.dataID))
	if err != nil {
		t.Fatalf("Start stop test failed: %v", err)
	}
	<-started
	if err := te.svc.Stop(); err != nil {
		t.Fatalf("Stop failed: %v", err)
	}
	stopRec := waitForRunStatus(t, te.svc, stopRunID, StatusStopped)
	waitForTaskIdle(t, te.tasks)

	var bestCkpt string
	err = te.database.SQL().QueryRow(`SELECT best_checkpoint FROM adapters WHERE run_id = ?`, stopRec.ID).Scan(&bestCkpt)
	if err != nil {
		t.Fatalf("expected partial checkpoint registered on stop: %v", err)
	}
	if bestCkpt != "0000020_adapters.safetensors" {
		t.Errorf("best_checkpoint=%q, want 0000020_adapters.safetensors", bestCkpt)
	}

	// 删除已停止任务及其磁盘目录，并确认不残留悬空 adapters 记录。
	if err := te.svc.DeleteRun(stopRec.ID, true); err != nil {
		t.Fatalf("DeleteRun failed: %v", err)
	}
	if _, err := os.Stat(filepath.Dir(stopRec.AdapterDir)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("expected run dir deleted, stat err=%v", err)
	}
	var leftoverAdapters int
	if err := te.database.SQL().QueryRow(`SELECT COUNT(*) FROM adapters WHERE adapter_path = ?`, stopRec.AdapterDir).Scan(&leftoverAdapters); err != nil {
		t.Fatalf("count leftover adapters: %v", err)
	}
	if leftoverAdapters != 0 {
		t.Errorf("expected dangling adapter row deleted when deleteFiles=true, got count=%d", leftoverAdapters)
	}
}

func TestDeleteRunRefusesOutsideRunsRoot(t *testing.T) {
	te := setupTestEnv(t)

	outsideDir := filepath.Join(t.TempDir(), "important-external-data")
	outsideAdapters := filepath.Join(outsideDir, "adapters")
	if err := os.MkdirAll(outsideAdapters, 0o755); err != nil {
		t.Fatalf("mkdir outsideAdapters: %v", err)
	}
	sentinel := filepath.Join(outsideDir, "keep.txt")
	if err := os.WriteFile(sentinel, []byte("keep"), 0o644); err != nil {
		t.Fatalf("write sentinel: %v", err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO training_runs (id, name, base_model_id, dataset_id, adapter_dir, config_yaml, mode, status, started_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"ext-run", "外部目录任务", te.modelID, te.dataID, outsideAdapters, "iters: 10\n", "lora", StatusCompleted, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert external run: %v", err)
	}

	err := te.svc.DeleteRun("ext-run", true)
	if err == nil {
		t.Fatalf("expected DeleteRun to refuse deleting directory outside runs root")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Errorf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if _, statErr := os.Stat(sentinel); statErr != nil {
		t.Fatalf("external directory must remain untouched: %v", statErr)
	}
}

func TestStartRejectsInvalidHyperparams(t *testing.T) {
	te := setupTestEnv(t)
	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.StepsPerEval = 0

	_, err := te.svc.Start(context.Background(), cfg)
	if err == nil {
		t.Fatalf("expected Start to reject steps_per_eval=0")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Errorf("expected errorsx.AppError, got %T: %v", err, err)
	}
}

func TestFindBestCheckpointSkipsEmptyFiles(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "0000050_adapters.safetensors"), []byte("valid"), 0o644); err != nil {
		t.Fatalf("write valid ckpt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "0000100_adapters.safetensors"), nil, 0o644); err != nil {
		t.Fatalf("write empty step ckpt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "adapters.safetensors"), nil, 0o644); err != nil {
		t.Fatalf("write empty final ckpt: %v", err)
	}

	got, err := findBestCheckpoint(dir)
	if err != nil {
		t.Fatalf("findBestCheckpoint: %v", err)
	}
	if got != "0000050_adapters.safetensors" {
		t.Fatalf("got %q, want 0000050_adapters.safetensors", got)
	}
}

func TestStartRejectsEmptyValidDataset(t *testing.T) {
	te := setupTestEnv(t)
	now := time.Now().Unix()

	emptyDir := filepath.Join(te.paths.DatasetsDir(""), "ds-zero-valid")
	if err := os.MkdirAll(emptyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO datasets (id, name, dir_path, format_type, train_count, valid_count, test_count, pending_count, status, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"ds-zero-valid", "无验证集", emptyDir, "messages", 1, 0, 0, 0, "needs_more_samples", now,
	); err != nil {
		t.Fatal(err)
	}
	cfg := baseRunConfig(te.modelID, "ds-zero-valid")
	_, err := te.svc.Start(context.Background(), cfg)
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || !strings.Contains(appErr.UserMessage, "valid.jsonl 为空") {
		t.Fatalf("expected AppError mentioning valid.jsonl 为空, got %T: %v", err, err)
	}

	emptyFileDir := filepath.Join(te.paths.DatasetsDir(""), "ds-empty-valid-file")
	if err := os.MkdirAll(emptyFileDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(emptyFileDir, "valid.jsonl"), []byte("  \n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO datasets (id, name, dir_path, format_type, train_count, valid_count, test_count, pending_count, status, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"ds-empty-valid-file", "空验证文件", emptyFileDir, "messages", 5, 1, 0, 0, "ready", now,
	); err != nil {
		t.Fatal(err)
	}
	cfg2 := baseRunConfig(te.modelID, "ds-empty-valid-file")
	_, err = te.svc.Start(context.Background(), cfg2)
	if !errors.As(err, &appErr) || !strings.Contains(appErr.UserMessage, "valid.jsonl 为空") {
		t.Fatalf("expected AppError for empty valid.jsonl file, got %T: %v", err, err)
	}
}

func TestTrainStartRejectsAudioModel(t *testing.T) {
	te := setupTestEnv(t)
	now := time.Now().Unix()

	for _, tc := range []struct {
		id        string
		modelType string
		cfg       string
	}{
		{"asr-model", "qwen3_asr", `{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}`},
		{"tts-model", "qwen3_tts", `{"model_type":"qwen3_tts","tts_model_type":"base"}`},
	} {
		dir := filepath.Join(t.TempDir(), tc.id)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := te.database.SQL().Exec(
			`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
			 VALUES (?, ?, ?, ?, 0, 100, 'hf_cache', ?)`,
			tc.id, "Qwen/"+tc.id, dir, tc.modelType, now,
		); err != nil {
			t.Fatal(err)
		}

		cfg := baseRunConfig(tc.id, te.dataID)
		_, err := te.svc.Start(context.Background(), cfg)
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) || appErr.Code != "unsupported_model_capability" {
			t.Fatalf("model %s: expected unsupported_model_capability, got %T: %v", tc.id, err, err)
		}
	}
}
