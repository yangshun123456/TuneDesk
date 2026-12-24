package export

import (
	"context"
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
	"mlx-workbench/internal/task"
)

type testExportEnv struct {
	home          string
	paths         config.Paths
	settings      *config.Store
	database      *db.DB
	tasks         *task.Manager
	envSvc        *env.Service
	svc           *Service
	outDir        string
	llamaQuantize string
	convertScript string
	mlxPython     string
	ggufPython    string
	llamaModelID  string
	llamaDir      string
	qwen4ModelID  string
	qwen4Dir      string
	qwen16ModelID string
	qwen16Dir     string
	adapterID     string
	adapterDir    string

	eventsMu sync.Mutex
	events   []task.Event
}

func newTestExportEnv(t *testing.T) *testExportEnv {
	t.Helper()

	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs failed: %v", err)
	}
	settings := config.NewStore(paths)
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open failed: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })

	te := &testExportEnv{
		home:     home,
		paths:    paths,
		settings: settings,
		database: database,
		outDir:   filepath.Join(home, "exports"),
	}
	if err := os.MkdirAll(te.outDir, 0o755); err != nil {
		t.Fatalf("mkdir outDir failed: %v", err)
	}

	te.tasks = task.NewManager(func(ev task.Event) {
		te.eventsMu.Lock()
		te.events = append(te.events, ev)
		te.eventsMu.Unlock()
	})
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	te.envSvc = env.NewService(paths, settings, tokens, te.tasks)

	// 创建模拟可执行文件与转换脚本
	te.mlxPython = createExecutable(t, filepath.Join(paths.MLXVenvDir, "bin", "python"))
	te.ggufPython = createExecutable(t, filepath.Join(paths.GGUFVenvDir, "bin", "python"))
	te.llamaQuantize = createExecutable(t, filepath.Join(home, "bin", "llama-quantize"))
	te.convertScript = createFile(t, filepath.Join(home, "bin", "convert_hf_to_gguf.py"), "# dummy")

	// 创建模型目录与数据库记录
	const gib = int64(1024 * 1024 * 1024)
	te.llamaDir = createDummyModelDir(t, filepath.Join(home, "models", "llama-4bit"), "llama", 4)
	te.qwen4Dir = createDummyModelDir(t, filepath.Join(home, "models", "qwen2-4bit"), "qwen2", 4)
	te.qwen16Dir = createDummyModelDir(t, filepath.Join(home, "models", "qwen2-fp16"), "qwen2", 0)

	te.llamaModelID = "m-llama-4"
	te.qwen4ModelID = "m-qwen-4"
	te.qwen16ModelID = "m-qwen-16"

	insertModel := func(id, repoID, dir, modelType string, quantBits int, size int64) {
		t.Helper()
		if _, err := database.SQL().Exec(
			`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
			 VALUES (?, ?, ?, ?, ?, ?, 'manual', ?)`,
			id, repoID, dir, modelType, quantBits, size, time.Now().Unix(),
		); err != nil {
			t.Fatalf("insert model %s failed: %v", id, err)
		}
	}
	insertModel(te.llamaModelID, "mlx-community/Llama-3.2-1B-4bit", te.llamaDir, "llama", 4, 1*gib)
	insertModel(te.qwen4ModelID, "mlx-community/Qwen2.5-1.5B-4bit", te.qwen4Dir, "qwen2", 4, 1*gib)
	insertModel(te.qwen16ModelID, "Qwen/Qwen2.5-1.5B-Instruct", te.qwen16Dir, "qwen2", 0, 2*gib)

	// 创建 Adapter 目录（含 final 与 0000100 检查点）
	te.adapterDir = filepath.Join(home, "adapters", "ad-1")
	createFile(t, filepath.Join(te.adapterDir, "adapter_config.json"), `{"fine_tune_type":"lora"}`)
	createFile(t, filepath.Join(te.adapterDir, "adapters.safetensors"), "final-weights")
	createFile(t, filepath.Join(te.adapterDir, "0000100_adapters.safetensors"), "step-100-weights")
	te.adapterID = "ad-1"
	if _, err := database.SQL().Exec(
		`INSERT INTO adapters (id, name, base_model_id, adapter_path, best_checkpoint, notes, created_at)
		 VALUES (?, ?, ?, ?, ?, '', ?)`,
		te.adapterID, "客服LoRA", te.qwen4ModelID, te.adapterDir, "0000100_adapters.safetensors", time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert adapter failed: %v", err)
	}

	te.svc = NewService(paths, settings, database, te.tasks, te.envSvc)
	te.svc.freeDiskFn = func(string) (int64, error) {
		return 200 * gib, nil
	}
	te.svc.detectEnvFn = func(context.Context) (env.Status, error) {
		return env.Status{
			MLXVenvReady:      true,
			GGUFVenvReady:     true,
			LlamaQuantizePath: te.llamaQuantize,
			ConvertScriptPath: te.convertScript,
		}, nil
	}
	return te
}

func (te *testExportEnv) waitHeavyDone(t *testing.T) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if te.tasks.Active() == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for heavy task to finish")
}

func (te *testExportEnv) progressValues() []float64 {
	te.eventsMu.Lock()
	defer te.eventsMu.Unlock()
	var vals []float64
	for _, ev := range te.events {
		if ev.Type != task.EventProgress {
			continue
		}
		if p, ok := ev.Payload.(task.ProgressPayload); ok {
			vals = append(vals, p.Progress)
		}
	}
	return vals
}

func createExecutable(t *testing.T, path string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s failed: %v", path, err)
	}
	if err := os.WriteFile(path, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write executable %s failed: %v", path, err)
	}
	return path
}

func createFile(t *testing.T, path, content string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s failed: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write file %s failed: %v", path, err)
	}
	return path
}

func createDummyModelDir(t *testing.T, dir, modelType string, quantBits int) string {
	t.Helper()
	cfg := `{"model_type":"` + modelType + `"}`
	if quantBits > 0 {
		cfg = `{"model_type":"` + modelType + `","quantization":{"bits":4}}`
	}
	createFile(t, filepath.Join(dir, "config.json"), cfg)
	createFile(t, filepath.Join(dir, "model.safetensors"), "weights")
	return dir
}

func flagValue(args []string, flag string) string {
	for i := 0; i < len(args)-1; i++ {
		if args[i] == flag {
			return args[i+1]
		}
	}
	return ""
}

func hasFlag(args []string, flag string) bool {
	for _, a := range args {
		if a == flag {
			return true
		}
	}
	return false
}

func TestPreviewPlan_AndInsufficientDiskPreflight(t *testing.T) {
	te := newTestExportEnv(t)

	plan, err := te.svc.PreviewPlan(ExportRequest{
		BaseModelID: te.qwen4ModelID,
		Target:      TargetQ4KM,
	})
	if err != nil {
		t.Fatalf("PreviewPlan failed: %v", err)
	}
	if plan.Route != RouteLlamaCPP || !plan.NeedsDequantize {
		t.Fatalf("unexpected plan: %+v", plan)
	}

	// 磁盘空间不足时 StartExport 必须拦截并返回中文 AppError
	te.svc.freeDiskFn = func(string) (int64, error) {
		return 1 * 1024 * 1024 * 1024, nil // 1 GiB
	}
	_, err = te.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: te.qwen4ModelID,
		Target:      TargetQ4KM,
		OutputDir:   te.outDir,
		CleanupTemp: true,
	})
	if err == nil {
		t.Fatalf("expected insufficient disk error")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || appErr.Code != CodeInsufficientDisk {
		t.Fatalf("expected AppError(%s), got %T: %v", CodeInsufficientDisk, err, err)
	}
	if !strings.Contains(appErr.UserMessage, "预计需要") || !strings.Contains(appErr.UserMessage, "当前剩余") {
		t.Fatalf("unexpected disk error message: %q", appErr.UserMessage)
	}
}

func TestStartExport_NativeF16Success(t *testing.T) {
	te := newTestExportEnv(t)

	var (
		seenSpecs    []task.ProcessSpec
		tempHFDir    string
		stagedTarget string
	)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		seenSpecs = append(seenSpecs, spec)
		tempHFDir = flagValue(spec.Args, "--save-path")
		adapterPath := flagValue(spec.Args, "--adapter-path")
		if adapterPath != "" {
			if target, err := os.Readlink(filepath.Join(adapterPath, "adapters.safetensors")); err == nil {
				stagedTarget = target
			}
		}
		ggufName := flagValue(spec.Args, "--gguf-path")
		if ggufName == "" {
			ggufName = "ggml-model-f16.gguf"
		}
		createFile(t, filepath.Join(tempHFDir, ggufName), "native-f16-gguf-content")
		onLine("stdout", "export done 100%")
		return nil
	}

	jobID, err := te.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: te.llamaModelID,
		AdapterID:   te.adapterID,
		Checkpoint:  "0000100_adapters.safetensors",
		Target:      TargetF16,
		OutputName:  "llama-demo",
		OutputDir:   te.outDir,
		CleanupTemp: true,
	})
	if err != nil {
		t.Fatalf("StartExport failed: %v", err)
	}
	te.waitHeavyDone(t)

	if len(seenSpecs) != 1 {
		t.Fatalf("expected 1 command for native_f16, got %d", len(seenSpecs))
	}
	args := seenSpecs[0].Args
	if !hasFlag(args, "--export-gguf") || !hasFlag(args, "--dequantize") {
		t.Fatalf("expected --export-gguf and --dequantize in args: %v", args)
	}
	if filepath.Base(stagedTarget) != "0000100_adapters.safetensors" {
		t.Fatalf("expected staged checkpoint 0000100_adapters.safetensors, got %q", stagedTarget)
	}
	if _, err := os.Stat(tempHFDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected tempHFDir cleaned up, stat err=%v", err)
	}

	jobs, err := te.svc.ListJobs()
	if err != nil {
		t.Fatalf("ListJobs failed: %v", err)
	}
	if len(jobs) != 1 || jobs[0].ID != jobID {
		t.Fatalf("unexpected jobs list: %+v", jobs)
	}
	job := jobs[0]
	if job.Kind != string(task.KindExportGGUF) || job.Status != "completed" || job.TargetFormat != string(TargetF16) {
		t.Fatalf("unexpected job record: %+v", job)
	}
	data, err := os.ReadFile(job.OutputPath)
	if err != nil || string(data) != "native-f16-gguf-content" {
		t.Fatalf("unexpected output gguf at %q: err=%v content=%q", job.OutputPath, err, string(data))
	}
}

func TestStartExport_LlamaCPPQuantizedPipelineAndProgress(t *testing.T) {
	te := newTestExportEnv(t)

	var (
		mu        sync.Mutex
		seenSpecs []task.ProcessSpec
		tempHFDir string
		tempF16   string
	)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		mu.Lock()
		step := len(seenSpecs)
		seenSpecs = append(seenSpecs, spec)
		mu.Unlock()

		switch step {
		case 0:
			tempHFDir = flagValue(spec.Args, "--save-path")
			createFile(t, filepath.Join(tempHFDir, "model.safetensors"), "fp16-weights")
			onLine("stdout", "fusing 50%")
		case 1:
			tempF16 = flagValue(spec.Args, "--outfile")
			createFile(t, tempF16, "f16-gguf")
			onLine("stdout", "converting 50%")
		case 2:
			partOut := spec.Args[1]
			createFile(t, partOut, "q4km-gguf")
			onLine("stdout", "quantizing 50%")
		}
		return nil
	}

	jobID, err := te.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: te.qwen4ModelID,
		AdapterID:   te.adapterID,
		Target:      TargetQ4KM,
		OutputName:  "qwen-prod",
		OutputDir:   te.outDir,
		CleanupTemp: true,
	})
	if err != nil {
		t.Fatalf("StartExport failed: %v", err)
	}
	te.waitHeavyDone(t)

	if len(seenSpecs) != 3 {
		t.Fatalf("expected 3 pipeline steps (fuse, convert, quantize), got %d", len(seenSpecs))
	}

	// 验证三步命令顺序和参数
	if seenSpecs[0].Cmd != te.mlxPython || !hasFlag(seenSpecs[0].Args, "--dequantize") {
		t.Fatalf("unexpected step 0 (fuse): %+v", seenSpecs[0])
	}
	if seenSpecs[1].Cmd != te.ggufPython || seenSpecs[1].Args[0] != te.convertScript || seenSpecs[1].Args[1] != tempHFDir || flagValue(seenSpecs[1].Args, "--outtype") != "f16" {
		t.Fatalf("unexpected step 1 (convert): %+v", seenSpecs[1])
	}
	if seenSpecs[2].Cmd != te.llamaQuantize || seenSpecs[2].Args[0] != tempF16 || seenSpecs[2].Args[2] != "Q4_K_M" {
		t.Fatalf("unexpected step 2 (quantize): %+v", seenSpecs[2])
	}

	// 验证进度单调覆盖四个阶段
	prog := te.progressValues()
	var sawFuse, sawConvert, sawQuant, sawDone bool
	for i, v := range prog {
		if i > 0 && v < prog[i-1] {
			t.Fatalf("progress went backward: %v", prog)
		}
		switch {
		case v > 0 && v <= 0.35:
			sawFuse = true
		case v > 0.35 && v <= 0.70:
			sawConvert = true
		case v > 0.70 && v < 1.0:
			sawQuant = true
		case v == 1.0:
			sawDone = true
		}
	}
	if !sawFuse || !sawConvert || !sawQuant || !sawDone {
		t.Fatalf("expected progress across all 4 stages, got %v", prog)
	}

	// 临时目录应被清理且不留 .part 文件
	if _, err := os.Stat(filepath.Dir(tempHFDir)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected tempDir removed when CleanupTemp=true, stat err=%v", err)
	}
	entries, err := os.ReadDir(te.outDir)
	if err != nil {
		t.Fatalf("ReadDir outDir failed: %v", err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".part") {
			t.Fatalf("found leftover .part file: %s", e.Name())
		}
	}

	jobs, err := te.svc.ListJobs()
	if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "completed" {
		t.Fatalf("unexpected jobs after quantized export: err=%v jobs=%+v", err, jobs)
	}
	if _, err := os.Stat(jobs[0].OutputPath); err != nil {
		t.Fatalf("expected final gguf at %q, err=%v", jobs[0].OutputPath, err)
	}
}

func TestStartExport_LlamaCPPUnquantizedBranching(t *testing.T) {
	t.Run("no adapter skips fuse and passes base dir directly", func(t *testing.T) {
		te := newTestExportEnv(t)
		var seenSpecs []task.ProcessSpec
		te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			seenSpecs = append(seenSpecs, spec)
			outFile := flagValue(spec.Args, "--outfile")
			createFile(t, outFile, "direct-f16")
			return nil
		}

		if _, err := te.svc.StartExport(context.Background(), ExportRequest{
			BaseModelID: te.qwen16ModelID,
			Target:      TargetF16,
			OutputDir:   te.outDir,
			CleanupTemp: true,
		}); err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		if len(seenSpecs) != 1 {
			t.Fatalf("expected only convert step when no adapter and unquantized, got %d: %+v", len(seenSpecs), seenSpecs)
		}
		if seenSpecs[0].Args[1] != te.qwen16Dir {
			t.Fatalf("expected convert_hf_to_gguf input=%q, got %q", te.qwen16Dir, seenSpecs[0].Args[1])
		}
	})

	t.Run("with adapter runs fuse without dequantize", func(t *testing.T) {
		te := newTestExportEnv(t)
		var seenSpecs []task.ProcessSpec
		te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			seenSpecs = append(seenSpecs, spec)
			if len(seenSpecs) == 1 {
				createFile(t, filepath.Join(flagValue(spec.Args, "--save-path"), "model.safetensors"), "fused")
			} else {
				createFile(t, flagValue(spec.Args, "--outfile"), "fused-f16")
			}
			return nil
		}

		if _, err := te.svc.StartExport(context.Background(), ExportRequest{
			BaseModelID: te.qwen16ModelID,
			AdapterID:   te.adapterID,
			Target:      TargetF16,
			OutputDir:   te.outDir,
			CleanupTemp: true,
		}); err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		if len(seenSpecs) != 2 {
			t.Fatalf("expected 2 steps (fuse + convert), got %d", len(seenSpecs))
		}
		if hasFlag(seenSpecs[0].Args, "--dequantize") {
			t.Fatalf("should NOT pass --dequantize for unquantized base: %v", seenSpecs[0].Args)
		}
		if !hasFlag(seenSpecs[0].Args, "--adapter-path") {
			t.Fatalf("expected --adapter-path for fuse step: %v", seenSpecs[0].Args)
		}
	})
}

func TestStartExport_CleanupBehaviorOnFailureAndCancel(t *testing.T) {
	t.Run("convert failure with CleanupTemp=true deletes temp dir and partial gguf", func(t *testing.T) {
		te := newTestExportEnv(t)
		var (
			tempHFDir string
			tempF16   string
		)
		te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			if spec.Cmd == te.mlxPython {
				tempHFDir = flagValue(spec.Args, "--save-path")
				createFile(t, filepath.Join(tempHFDir, "model.safetensors"), "temp-fp16")
				return nil
			}
			tempF16 = flagValue(spec.Args, "--outfile")
			createFile(t, tempF16, "partial-gguf")
			onLine("stderr", "RuntimeError: convert failed")
			return errors.New("exit status 1")
		}

		jobID, err := te.svc.StartExport(context.Background(), ExportRequest{
			BaseModelID: te.qwen4ModelID,
			Target:      TargetF16,
			OutputDir:   te.outDir,
			CleanupTemp: true,
		})
		if err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		if _, err := os.Stat(tempHFDir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected tempHFDir removed, err=%v", err)
		}
		if _, err := os.Stat(tempF16); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected partial gguf removed, err=%v", err)
		}
		assertNoGGUFArtifacts(t, te.outDir)

		jobs, err := te.svc.ListJobs()
		if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "failed" {
			t.Fatalf("expected failed export job, err=%v jobs=%+v", err, jobs)
		}
		if jobs[0].ErrorSummary == "" {
			t.Fatalf("expected non-empty error_summary")
		}
	})

	t.Run("ctx cancel with CleanupTemp=true deletes temp dir and marks stopped", func(t *testing.T) {
		te := newTestExportEnv(t)
		var (
			tempHFDir string
			tempF16   string
		)
		inConvert := make(chan struct{})
		te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			if spec.Cmd == te.mlxPython {
				tempHFDir = flagValue(spec.Args, "--save-path")
				createFile(t, filepath.Join(tempHFDir, "model.safetensors"), "temp-fp16")
				return nil
			}
			tempF16 = flagValue(spec.Args, "--outfile")
			createFile(t, tempF16, "partial-gguf")
			close(inConvert)
			<-ctx.Done()
			return ctx.Err()
		}

		jobID, err := te.svc.StartExport(context.Background(), ExportRequest{
			BaseModelID: te.qwen4ModelID,
			Target:      TargetQ4KM,
			OutputDir:   te.outDir,
			CleanupTemp: true,
		})
		if err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		<-inConvert
		if err := te.tasks.StopActive(3 * time.Second); err != nil {
			t.Fatalf("StopActive failed: %v", err)
		}

		if _, err := os.Stat(tempHFDir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected tempHFDir removed on cancel, err=%v", err)
		}
		if _, err := os.Stat(tempF16); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected tempF16 removed on cancel, err=%v", err)
		}
		assertNoGGUFArtifacts(t, te.outDir)

		jobs, err := te.svc.ListJobs()
		if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "stopped" {
			t.Fatalf("expected stopped export job, err=%v jobs=%+v", err, jobs)
		}
	})

	t.Run("convert failure with CleanupTemp=false preserves temp FP16 dir", func(t *testing.T) {
		te := newTestExportEnv(t)
		var tempHFDir string
		te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			if spec.Cmd == te.mlxPython {
				tempHFDir = flagValue(spec.Args, "--save-path")
				createFile(t, filepath.Join(tempHFDir, "model.safetensors"), "keep-me")
				return nil
			}
			createFile(t, flagValue(spec.Args, "--outfile"), "partial-gguf")
			return errors.New("convert boom")
		}

		jobID, err := te.svc.StartExport(context.Background(), ExportRequest{
			BaseModelID: te.qwen4ModelID,
			Target:      TargetF16,
			OutputDir:   te.outDir,
			CleanupTemp: false,
		})
		if err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		if _, err := os.Stat(filepath.Join(tempHFDir, "model.safetensors")); err != nil {
			t.Fatalf("expected tempFP16 preserved when CleanupTemp=false, err=%v", err)
		}
		assertNoGGUFArtifacts(t, te.outDir)

		jobs, err := te.svc.ListJobs()
		if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "failed" {
			t.Fatalf("expected failed export job, err=%v jobs=%+v", err, jobs)
		}
	})

	t.Run("cancel racing with final step exit 0 stops native_f16 without committing gguf", func(t *testing.T) {
		te := newTestExportEnv(t)
		ctx, cancel := context.WithCancel(context.Background())
		te.svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			tempHFDir := flagValue(spec.Args, "--save-path")
			ggufName := flagValue(spec.Args, "--gguf-path")
			createFile(t, filepath.Join(tempHFDir, ggufName), "should-not-commit")
			cancel()
			return nil
		}

		jobID, err := te.svc.StartExport(ctx, ExportRequest{
			BaseModelID: te.llamaModelID,
			Target:      TargetF16,
			OutputName:  "race-native",
			OutputDir:   te.outDir,
			CleanupTemp: true,
		})
		if err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		assertNoGGUFArtifacts(t, te.outDir)
		jobs, err := te.svc.ListJobs()
		if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "stopped" {
			t.Fatalf("expected stopped job on cancel race (native_f16), err=%v jobs=%+v", err, jobs)
		}
		if _, err := os.Stat(jobs[0].OutputPath); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("final gguf %q should not exist after cancel race, stat err=%v", jobs[0].OutputPath, err)
		}
	})

	t.Run("cancel racing with final step exit 0 stops llama_cpp without committing gguf", func(t *testing.T) {
		te := newTestExportEnv(t)
		ctx, cancel := context.WithCancel(context.Background())
		te.svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
			switch spec.Cmd {
			case te.mlxPython:
				createFile(t, filepath.Join(flagValue(spec.Args, "--save-path"), "model.safetensors"), "fp16")
			case te.ggufPython:
				createFile(t, flagValue(spec.Args, "--outfile"), "f16-gguf")
			case te.llamaQuantize:
				createFile(t, spec.Args[1], "should-not-commit")
				cancel()
			}
			return nil
		}

		jobID, err := te.svc.StartExport(ctx, ExportRequest{
			BaseModelID: te.qwen4ModelID,
			Target:      TargetQ4KM,
			OutputName:  "race-llamacpp",
			OutputDir:   te.outDir,
			CleanupTemp: true,
		})
		if err != nil {
			t.Fatalf("StartExport failed: %v", err)
		}
		te.waitHeavyDone(t)

		assertNoGGUFArtifacts(t, te.outDir)
		jobs, err := te.svc.ListJobs()
		if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "stopped" {
			t.Fatalf("expected stopped job on cancel race (llama_cpp), err=%v jobs=%+v", err, jobs)
		}
		if _, err := os.Stat(jobs[0].OutputPath); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("final gguf %q should not exist after cancel race, stat err=%v", jobs[0].OutputPath, err)
		}
	})
}

func assertNoGGUFArtifacts(t *testing.T, outDir string) {
	t.Helper()
	entries, err := os.ReadDir(outDir)
	if err != nil {
		t.Fatalf("ReadDir %q failed: %v", outDir, err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".gguf") || strings.HasSuffix(e.Name(), ".part") {
			t.Fatalf("found leftover artifact %q in %q", e.Name(), outDir)
		}
	}
}

func TestWriteModelfile_AndImportToOllama(t *testing.T) {
	te := newTestExportEnv(t)
	ggufPath := createFile(t, filepath.Join(te.outDir, "qwen-demo.gguf"), "gguf")

	mfPath, err := te.svc.WriteModelfile(ggufPath, "qwen2", "你是专业助理。")
	if err != nil {
		t.Fatalf("WriteModelfile failed: %v", err)
	}
	content, err := os.ReadFile(mfPath)
	if err != nil {
		t.Fatalf("ReadFile Modelfile failed: %v", err)
	}
	if !strings.Contains(string(content), `FROM "`+ggufPath+`"`) || !strings.Contains(string(content), "你是专业助理。") {
		t.Fatalf("unexpected Modelfile content:\n%s", string(content))
	}

	// 未找到 ollama 时应报错
	te.svc.lookPathFn = func(string) (string, error) {
		return "", errors.New("not found")
	}
	if err := te.svc.ImportToOllama(context.Background(), "my-qwen:latest", mfPath); err == nil {
		t.Fatalf("expected error when ollama missing from PATH")
	}

	// 非法模型名应报错
	te.svc.lookPathFn = func(string) (string, error) {
		return "/opt/homebrew/bin/ollama", nil
	}
	if err := te.svc.ImportToOllama(context.Background(), "bad name with space", mfPath); err == nil {
		t.Fatalf("expected error for invalid model name")
	}

	// 正常导入调用 ollama create <name> -f <modelfilePath>
	var gotSpec task.ProcessSpec
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		gotSpec = spec
		return nil
	}
	if err := te.svc.ImportToOllama(context.Background(), "my-qwen:latest", mfPath); err != nil {
		t.Fatalf("ImportToOllama failed: %v", err)
	}
	if gotSpec.Cmd != "/opt/homebrew/bin/ollama" {
		t.Fatalf("Cmd = %q, want /opt/homebrew/bin/ollama", gotSpec.Cmd)
	}
	wantArgs := []string{"create", "my-qwen:latest", "-f", mfPath}
	if strings.Join(gotSpec.Args, "|") != strings.Join(wantArgs, "|") {
		t.Fatalf("Args = %v, want %v", gotSpec.Args, wantArgs)
	}
}
