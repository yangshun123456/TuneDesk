package train

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

func setupTorchTestEnv(t *testing.T, provider string, repoID string, cfgJSON string) *testEnv {
	t.Helper()
	te := setupTestEnv(t)

	// 创建假的 torch Python 可执行文件与 torch_train_helper.py。
	torchPy := env.VenvPythonPathForOS(runtime.GOOS, te.paths.TorchVenvDir)
	if err := os.MkdirAll(filepath.Dir(torchPy), 0o755); err != nil {
		t.Fatalf("mkdir torch python dir: %v", err)
	}
	if err := os.WriteFile(torchPy, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatalf("write fake torch python: %v", err)
	}
	if err := os.WriteFile(filepath.Join(te.paths.ScriptsDir, "torch_train_helper.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatalf("write fake torch_train_helper.py: %v", err)
	}

	// 更新底座模型目录与 config.json。
	modelDir := filepath.Join(filepath.Dir(te.paths.AppSupportDir), "models", "hf-qwen-1.5b")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatalf("mkdir hf modelDir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(cfgJSON), 0o644); err != nil {
		t.Fatalf("write model config.json: %v", err)
	}
	if _, err := te.database.SQL().Exec(
		`UPDATE models SET repo_id = ?, local_path = ?, quant_bits = 0 WHERE id = ?`,
		repoID, modelDir, te.modelID,
	); err != nil {
		t.Fatalf("update model: %v", err)
	}

	te.svc.backendFn = func() string { return "torch" }
	te.svc.runtimePythonFn = func() string { return torchPy }
	te.svc.detectEnvFn = func(ctx context.Context) (env.Status, error) {
		gpu := &env.GPUInfo{Index: 1, Name: "Test GPU", VRAMGB: 12}
		return env.Status{
			Platform:     "windows",
			Backend:      "torch",
			Provider:     provider,
			SelectedGPU:  gpu,
			VRAMGB:       12,
			Capabilities: env.BuildCapabilities("windows", provider, false, gpu),
		}, nil
	}
	return te
}

func TestParseJSONEventLine_MixedNoise(t *testing.T) {
	noiseLines := []string{
		"",
		"   \r\n",
		"Loading checkpoint shards: 100%|██████████| 2/2 [00:01<00:00,  1.80it/s]",
		"UserWarning: Flash attention is not available on this device.",
		`{"event":"metric","step":10,"loss":`,
		`{"foo":"bar"}`,
		`{"event":"unknown_kind","message":"hi"}`,
		`{"event":"metric","split":"train","step":5}`,
		`{"event":"metric","split":"train","step":5,"loss":"not-a-number"}`,
	}
	for _, line := range noiseLines {
		if ev, ok := ParseJSONEventLine(line); ok {
			t.Errorf("ParseJSONEventLine(%q) unexpectedly succeeded: %+v", line, ev)
		}
	}

	// init
	initEv, ok := ParseJSONEventLine(`{"event":"init","provider":"cuda","device":"cuda:1","dtype":"bf16","trainable_params":123456}`)
	if !ok || initEv.Event != "init" || initEv.Provider != "cuda" || initEv.Device != "cuda:1" || initEv.DType != "bf16" || initEv.TrainableParams != 123456 {
		t.Fatalf("unexpected init event: ok=%v ev=%+v", ok, initEv)
	}

	// train metric
	trainEv, ok := ParseJSONEventLine(`{"event":"metric","split":"train","step":10,"loss":2.345,"lr":1e-5,"it_per_sec":0.8,"tok_per_sec":256.5,"peak_mem_gb":5.25}`)
	if !ok || trainEv.Event != "metric" {
		t.Fatalf("expected valid train metric, got ok=%v ev=%+v", ok, trainEv)
	}
	if trainEv.Metric.Step != 10 || trainEv.Metric.Split != "train" || !almostEqual(trainEv.Metric.Loss, 2.345, 1e-6) ||
		!almostEqual(trainEv.Metric.LR, 1e-5, 1e-10) || !almostEqual(trainEv.Metric.ItPerSec, 0.8, 1e-6) ||
		!almostEqual(trainEv.Metric.TokPerSec, 256.5, 1e-6) || !almostEqual(trainEv.Metric.PeakMemGB, 5.25, 1e-6) {
		t.Fatalf("unexpected train MetricPoint: %+v", trainEv.Metric)
	}

	// val metric
	valEv, ok := ParseJSONEventLine(`{"event":"metric","split":"val","step":50,"loss":1.91,"lr":8e-6,"it_per_sec":0.4,"tok_per_sec":0,"peak_mem_gb":5.4}`)
	if !ok || valEv.Event != "metric" || valEv.Metric.Split != "val" || valEv.Metric.Step != 50 || !almostEqual(valEv.Metric.Loss, 1.91, 1e-6) {
		t.Fatalf("unexpected val metric: ok=%v ev=%+v", ok, valEv)
	}

	// saved
	savedEv, ok := ParseJSONEventLine(`{"event":"saved","step":50,"path":"C:\\runs\\r1\\adapters\\checkpoints\\step-50"}`)
	if !ok || savedEv.Event != "saved" || savedEv.Step != 50 || !strings.Contains(savedEv.Path, "step-50") {
		t.Fatalf("unexpected saved event: ok=%v ev=%+v", ok, savedEv)
	}

	// warning
	warnEv, ok := ParseJSONEventLine(`{"event":"warning","code":"dml_fp16_fallback","message":"DirectML 已回退 FP32"}`)
	if !ok || warnEv.Event != "warning" || warnEv.Code != "dml_fp16_fallback" || warnEv.Message == "" {
		t.Fatalf("unexpected warning event: ok=%v ev=%+v", ok, warnEv)
	}

	// done
	doneEv, ok := ParseJSONEventLine(`{"event":"done","final_step":100,"best_val_loss":1.75}`)
	if !ok || doneEv.Event != "done" || doneEv.FinalStep != 100 || !almostEqual(doneEv.BestValLoss, 1.75, 1e-6) {
		t.Fatalf("unexpected done event: ok=%v ev=%+v", ok, doneEv)
	}

	// error
	errEv, ok := ParseJSONEventLine(`{"event":"error","code":"RuntimeError","message":"CUDA out of memory"}`)
	if !ok || errEv.Event != "error" || errEv.Code != "RuntimeError" || !strings.Contains(errEv.Message, "CUDA out of memory") {
		t.Fatalf("unexpected error event: ok=%v ev=%+v", ok, errEv)
	}
}

func TestStartTorchBackend_RejectsMLXModel(t *testing.T) {
	te := setupTorchTestEnv(t, "cuda", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", `{"model_type":"qwen2","quantization":{"bits":4,"group_size":64}}`)

	spawned := false
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		spawned = true
		return nil
	}

	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.Mode = ModeLoRA
	_, err := te.svc.Start(context.Background(), cfg)
	if err == nil {
		t.Fatal("expected Start on torch backend to reject MLX model")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if !strings.Contains(appErr.UserMessage, "MLX") {
		t.Errorf("expected Chinese error mentioning MLX, got %q", appErr.UserMessage)
	}
	if spawned {
		t.Fatal("process must not be spawned when rejecting MLX model")
	}
}

func TestStartTorchBackend_RejectsUnsupportedMode(t *testing.T) {
	te := setupTorchTestEnv(t, "directml", "Qwen/Qwen2.5-1.5B-Instruct", `{"model_type":"qwen2","torch_dtype":"bfloat16"}`)

	spawned := false
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		spawned = true
		return nil
	}

	for _, mode := range []string{ModeQLoRA, ModeDoRA} {
		cfg := baseRunConfig(te.modelID, te.dataID)
		cfg.Mode = mode
		_, err := te.svc.Start(context.Background(), cfg)
		if err == nil {
			t.Fatalf("expected directml to reject mode %q", mode)
		}
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) {
			t.Fatalf("expected errorsx.AppError for mode %q, got %T: %v", mode, err, err)
		}
		if spawned {
			t.Fatalf("process must not spawn for unsupported mode %q", mode)
		}
	}
}

func TestStartTorchBackend_SpawnsHelperAndForksPEFTCheckpoint(t *testing.T) {
	te := setupTorchTestEnv(t, "cuda", "Qwen/Qwen2.5-1.5B-Instruct", `{"model_type":"qwen2","torch_dtype":"bfloat16"}`)

	// 创建父训练 PEFT 检查点目录 checkpoints/step-50。
	parentAdapterDir := filepath.Join(te.paths.RunsDir(""), "parent-torch-1", "adapters")
	parentCkptDir := filepath.Join(parentAdapterDir, "checkpoints", "step-50")
	if err := os.MkdirAll(parentCkptDir, 0o755); err != nil {
		t.Fatalf("mkdir parentCkptDir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(parentCkptDir, "adapter_config.json"), []byte(`{"r":8}`), 0o644); err != nil {
		t.Fatalf("write parent adapter_config.json: %v", err)
	}
	if err := os.WriteFile(filepath.Join(parentCkptDir, "adapter_model.safetensors"), []byte("parent-peft-weights"), 0o644); err != nil {
		t.Fatalf("write parent adapter_model.safetensors: %v", err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO training_runs (id, name, base_model_id, dataset_id, adapter_dir, config_yaml, mode, status, started_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"parent-torch-1", "父Torch训练", te.modelID, te.dataID, parentAdapterDir, `{"iters":50}`, "lora", StatusCompleted, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert parent run: %v", err)
	}

	var (
		mu          sync.Mutex
		emitted     []MetricPoint
		seenArgs    []string
		seenCfgPath string
		seenCfg     map[string]any
	)
	te.svc.SetOnMetric(func(runID string, pt MetricPoint) {
		mu.Lock()
		emitted = append(emitted, pt)
		mu.Unlock()
	})
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		seenArgs = append([]string(nil), spec.Args...)
		if len(spec.Args) != 3 || spec.Args[1] != "--config" {
			return errors.New("unexpected args")
		}
		seenCfgPath = spec.Args[2]
		raw, err := os.ReadFile(seenCfgPath)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(raw, &seenCfg); err != nil {
			return err
		}
		childAdapterDir, _ := seenCfg["adapter_dir"].(string)
		childCkptDir := filepath.Join(childAdapterDir, "checkpoints", "step-100")
		if err := os.MkdirAll(childCkptDir, 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(childCkptDir, "adapter_config.json"), []byte(`{"r":8}`), 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(childCkptDir, "adapter_model.safetensors"), []byte("child-peft-weights"), 0o644); err != nil {
			return err
		}
		// 混入噪声行、warning 与结构化 JSON 事件。
		onLine("stdout", `{"event":"init","provider":"cuda","device":"cuda:1","dtype":"bf16","trainable_params":884736}`)
		onLine("stdout", "Loading shards: 50%|#####     | 1/2")
		onLine("stdout", `{"event":"metric","split":"train","step":10,"loss":2.20,"lr":1e-5,"it_per_sec":1.2,"tok_per_sec":320,"peak_mem_gb":6.1}`)
		onLine("stdout", `{"event":"warning","code":"test_warn","message":"minor warning"}`)
		onLine("stdout", `{"event":"metric","split":"val","step":50,"loss":1.65,"lr":8e-6,"it_per_sec":0.5,"tok_per_sec":0,"peak_mem_gb":6.2}`)
		onLine("stdout", `{"event":"saved","step":100,"path":"`+filepath.ToSlash(childCkptDir)+`"}`)
		onLine("stdout", `{"event":"metric","split":"train","step":100,"loss":1.25,"lr":1e-6,"it_per_sec":1.3,"tok_per_sec":340,"peak_mem_gb":6.3}`)
		onLine("stdout", `{"event":"done","final_step":100,"best_val_loss":1.65}`)
		return nil
	}

	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.Name = "torch-forked"
	cfg.Mode = ModeQLoRA
	cfg.DType = "bf16"
	cfg.ParentRunID = "parent-torch-1"
	cfg.ParentCheckpoint = "" // 自动选取父训练 checkpoints/step-50

	childID, err := te.svc.Start(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Start torch backend failed: %v", err)
	}
	childRec := waitForRunStatus(t, te.svc, childID, StatusCompleted)
	waitForTaskIdle(t, te.tasks)

	if len(seenArgs) != 3 || filepath.Base(seenArgs[0]) != "torch_train_helper.py" || seenArgs[1] != "--config" {
		t.Fatalf("unexpected helper args: %v", seenArgs)
	}
	if seenCfgPath != filepath.Join(childRec.AdapterDir, "train_config.json") {
		t.Errorf("config path=%q, want %q", seenCfgPath, filepath.Join(childRec.AdapterDir, "train_config.json"))
	}
	if childRec.AdapterDir == parentAdapterDir {
		t.Fatalf("forked resume must create brand-new adapter_dir, got parent dir %q", childRec.AdapterDir)
	}
	if childRec.ParentRunID != "parent-torch-1" || childRec.ParentCheckpoint != parentCkptDir {
		t.Errorf("unexpected parent linkage: run=%q ckpt=%q (want %q)", childRec.ParentRunID, childRec.ParentCheckpoint, parentCkptDir)
	}
	if got, _ := seenCfg["provider"].(string); got != "cuda" {
		t.Errorf("provider=%q, want cuda", got)
	}
	if got, _ := seenCfg["gpu_index"].(float64); int(got) != 1 {
		t.Errorf("gpu_index=%v, want 1", got)
	}
	if got, _ := seenCfg["dtype"].(string); got != "bf16" {
		t.Errorf("dtype=%q, want bf16", got)
	}
	if got, _ := seenCfg["resume_from_checkpoint"].(string); got != parentCkptDir {
		t.Errorf("resume_from_checkpoint=%q, want %q", got, parentCkptDir)
	}
	if childRec.BestValLoss == nil || !almostEqual(*childRec.BestValLoss, 1.65, 1e-6) {
		t.Errorf("BestValLoss=%v, want 1.65", childRec.BestValLoss)
	}
	if childRec.FinalTrainLoss == nil || !almostEqual(*childRec.FinalTrainLoss, 1.25, 1e-6) {
		t.Errorf("FinalTrainLoss=%v, want 1.25", childRec.FinalTrainLoss)
	}

	mu.Lock()
	emittedCount := len(emitted)
	mu.Unlock()
	if emittedCount != 3 {
		t.Fatalf("onMetric called %d times, want 3", emittedCount)
	}

	var bestCkpt string
	if err := te.database.SQL().QueryRow(`SELECT best_checkpoint FROM adapters WHERE run_id = ?`, childID).Scan(&bestCkpt); err != nil {
		t.Fatalf("expected adapter registered for torch run: %v", err)
	}
	if bestCkpt != "checkpoints/step-100" {
		t.Errorf("best_checkpoint=%q, want checkpoints/step-100", bestCkpt)
	}

	// 验证父目录原权重未被改动。
	parentBytes, err := os.ReadFile(filepath.Join(parentCkptDir, "adapter_model.safetensors"))
	if err != nil || string(parentBytes) != "parent-peft-weights" {
		t.Fatalf("parent PEFT checkpoint modified: %q err=%v", string(parentBytes), err)
	}
}

func TestEstimateMemoryForBackend_DirectMLUsesVRAM(t *testing.T) {
	const model3BBytes int64 = 6 * 1024 * 1024 * 1024 // ~6 GiB BF16 weights on disk

	dmlCfg := RunConfig{
		Mode:           ModeLoRA,
		DType:          "auto",
		BatchSize:      1,
		MaxSeqLength:   1024,
		NumLayers:      16,
		LoRARank:       8,
		GradCheckpoint: true,
	}
	dmlFP32Cfg := dmlCfg
	dmlFP32Cfg.DType = "fp32"
	cudaQLoRACfg := dmlCfg
	cudaQLoRACfg.Mode = ModeQLoRA

	dmlEst := EstimateMemoryForBackend(dmlCfg, model3BBytes, "torch", "directml", 12.0)
	dmlFP32Est := EstimateMemoryForBackend(dmlFP32Cfg, model3BBytes, "torch", "directml", 12.0)
	cudaEst := EstimateMemoryForBackend(cudaQLoRACfg, model3BBytes, "torch", "cuda", 12.0)

	if dmlEst.MaxGB <= cudaEst.MaxGB {
		t.Fatalf("expected DirectML estimate (%.2f GB) > CUDA QLoRA estimate (%.2f GB)", dmlEst.MaxGB, cudaEst.MaxGB)
	}
	if dmlFP32Est.MaxGB <= dmlEst.MaxGB {
		t.Fatalf("expected DirectML FP32 estimate (%.2f GB) > DirectML auto estimate (%.2f GB)", dmlFP32Est.MaxGB, dmlEst.MaxGB)
	}
	wantRatio := round2(dmlEst.MaxGB / 12.0)
	if !almostEqual(dmlEst.UsageRatio, wantRatio, 1e-4) {
		t.Fatalf("DirectML UsageRatio=%.4f, want %.4f (denominator must be 12 GB VRAM)", dmlEst.UsageRatio, wantRatio)
	}

	// macOS / mlx 路径应与现有 EstimateMemory 完全一致。
	mlxEst := EstimateMemoryForBackend(cudaQLoRACfg, model7B4BitBytes, "mlx", "mlx", 16.0)
	legacyEst := EstimateMemory(cudaQLoRACfg, model7B4BitBytes, 4, 16.0)
	if mlxEst != legacyEst {
		t.Fatalf("mlx EstimateMemoryForBackend=%+v != legacy EstimateMemory=%+v", mlxEst, legacyEst)
	}
}

func TestStartTorchBackend_EmptyErrorEventOnExitZeroMarksFailed(t *testing.T) {
	te := setupTorchTestEnv(t, "cuda", "Qwen/Qwen2.5-1.5B-Instruct", `{"model_type":"qwen2","torch_dtype":"bfloat16"}`)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		onLine("stdout", `{"event":"error","code":"E_BOOM","message":""}`)
		return nil
	}

	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.Mode = ModeLoRA
	runID, err := te.svc.Start(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	rec := waitForRunStatus(t, te.svc, runID, StatusFailed)
	waitForTaskIdle(t, te.tasks)
	if rec.Status != StatusFailed {
		t.Fatalf("Status = %q, want %q", rec.Status, StatusFailed)
	}
	if rec.ErrorSummary == "" {
		t.Fatal("expected non-empty ErrorSummary for empty error event")
	}
	ids := te.tasks.RecentTaskIDs(5)
	if len(ids) == 0 {
		t.Fatal("expected task log record")
	}
	var logs strings.Builder
	for _, entry := range te.tasks.Logs(ids[len(ids)-1]) {
		logs.WriteString(entry.Line)
		logs.WriteByte('\n')
	}
	if !strings.Contains(logs.String(), "E_BOOM") {
		t.Fatalf("expected fallback code E_BOOM in task logs, got %q", logs.String())
	}
}

func TestStartTorchBackend_MetricsDoNotEvictStderrTraceback(t *testing.T) {
	te := setupTorchTestEnv(t, "cuda", "Qwen/Qwen2.5-1.5B-Instruct", `{"model_type":"qwen2","torch_dtype":"bfloat16"}`)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		onLine("stderr", "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB")
		for i := 1; i <= 150; i++ {
			onLine("stdout", `{"event":"metric","split":"train","step":1,"loss":1.5,"lr":1e-5,"it_per_sec":1.0,"tok_per_sec":100,"peak_mem_gb":4.0}`)
		}
		return errors.New("exit status 1")
	}

	cfg := baseRunConfig(te.modelID, te.dataID)
	cfg.Mode = ModeLoRA
	runID, err := te.svc.Start(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	rec := waitForRunStatus(t, te.svc, runID, StatusFailed)
	waitForTaskIdle(t, te.tasks)
	if !strings.Contains(rec.ErrorSummary, "显存") && !strings.Contains(rec.ErrorSummary, "VRAM") {
		t.Fatalf("expected stderr OOM to survive JSON metric lines, got %q", rec.ErrorSummary)
	}
}
