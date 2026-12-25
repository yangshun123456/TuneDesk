package export

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"mlx-workbench/internal/env"
	"mlx-workbench/internal/task"
)

type windowsExportTestEnv struct {
	*testExportEnv
	torchPython      string
	llamaQuantizeExe string
	hfModelID        string
	hfModelDir       string
	peftAdapterID    string
	peftAdapterDir   string
}

func newWindowsExportTestEnv(t *testing.T) *windowsExportTestEnv {
	t.Helper()
	te := newTestExportEnv(t)

	// 移除独立 gguf-venv，验证 torch 后端完全复用 torch-venv。
	_ = os.RemoveAll(te.paths.GGUFVenvDir)

	torchPy := createExecutable(t, env.VenvPythonPathForOS(runtime.GOOS, te.paths.TorchVenvDir))
	llamaExe := createExecutable(t, filepath.Join(te.home, "bin", "llama-quantize.exe"))

	hfDir := createDummyModelDir(t, filepath.Join(te.home, "models", "hf-llama-fp16"), "llama", 0)
	hfModelID := "m-hf-llama-fp16"
	const gib = int64(1024 * 1024 * 1024)
	if _, err := te.database.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, 'manual', ?)`,
		hfModelID, "Qwen/HF-Llama-FP16", hfDir, "llama", 0, 1*gib, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert hf model failed: %v", err)
	}

	peftDir := filepath.Join(te.home, "adapters", "peft-1")
	createFile(t, filepath.Join(peftDir, "adapter_config.json"), `{"peft_type":"LORA","r":16}`)
	createFile(t, filepath.Join(peftDir, "adapter_model.safetensors"), "root-peft")
	createFile(t, filepath.Join(peftDir, "checkpoints", "step-50", "adapter_config.json"), `{"peft_type":"LORA","r":16}`)
	createFile(t, filepath.Join(peftDir, "checkpoints", "step-50", "adapter_model.safetensors"), "step-50-peft")
	peftAdapterID := "peft-1"
	if _, err := te.database.SQL().Exec(
		`INSERT INTO adapters (id, name, base_model_id, adapter_path, best_checkpoint, notes, created_at)
		 VALUES (?, ?, ?, ?, ?, '', ?)`,
		peftAdapterID, "WindowsPEFT", hfModelID, peftDir, "adapter_model.safetensors", time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert peft adapter failed: %v", err)
	}

	te.svc.backendFn = func() string { return "torch" }
	te.svc.runtimePythonFn = func() string { return torchPy }
	te.svc.detectEnvFn = func(context.Context) (env.Status, error) {
		return env.Status{
			Backend:           "torch",
			Provider:          "cuda",
			RuntimeVenvReady:  true,
			GGUFVenvReady:     true,
			LlamaQuantizePath: llamaExe,
			ConvertScriptPath: te.convertScript,
		}, nil
	}

	return &windowsExportTestEnv{
		testExportEnv:    te,
		torchPython:      torchPy,
		llamaQuantizeExe: llamaExe,
		hfModelID:        hfModelID,
		hfModelDir:       hfDir,
		peftAdapterID:    peftAdapterID,
		peftAdapterDir:   peftDir,
	}
}

func TestBuildPlanForBackend_TorchNeverUsesNativeF16(t *testing.T) {
	const gib = int64(1024 * 1024 * 1024)

	plan := BuildPlanForBackend("torch", "llama", 0, 1*gib, TargetF16, true, true)
	if plan.Route != RouteLlamaCPP {
		t.Fatalf("Route = %q, want %q (torch must never use native_f16)", plan.Route, RouteLlamaCPP)
	}
	if !plan.NeedsLlamaCPP || !plan.NeedsGGUFVenv {
		t.Fatalf("expected NeedsLlamaCPP and NeedsGGUFVenv true on torch, got %+v", plan)
	}

	// 缺失依赖提示应使用 Windows 文案（不含 brew install）。
	missingPlan := BuildPlanForBackend("torch", "llama", 0, 1*gib, TargetQ4KM, false, false)
	joined := strings.Join(missingPlan.Warnings, "\n")
	if strings.Contains(strings.ToLower(joined), "brew install") {
		t.Fatalf("torch warnings must not mention brew install: %q", joined)
	}
	if !strings.Contains(joined, "补齐 GGUF 依赖") {
		t.Fatalf("torch warnings should guide user to click 补齐 GGUF 依赖: %q", joined)
	}

	// BuildPlan 默认仍委托 mlx，保持原生快速路径。
	mlxPlan := BuildPlan("llama", 0, 1*gib, TargetF16, true, true)
	if mlxPlan.Route != RouteNativeF16 {
		t.Fatalf("MLX default BuildPlan Route = %q, want %q", mlxPlan.Route, RouteNativeF16)
	}
}

func TestStartExport_TorchNoAdapterSkipsFuseAndReusesTorchVenv(t *testing.T) {
	we := newWindowsExportTestEnv(t)

	var (
		mu        sync.Mutex
		seenSpecs []task.ProcessSpec
		tempF16   string
	)
	we.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		mu.Lock()
		step := len(seenSpecs)
		seenSpecs = append(seenSpecs, spec)
		mu.Unlock()
		switch step {
		case 0:
			tempF16 = flagValue(spec.Args, "--outfile")
			createFile(t, tempF16, "f16-gguf")
		case 1:
			createFile(t, spec.Args[1], "q4km-gguf")
		}
		return nil
	}

	jobID, err := we.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: we.hfModelID,
		Target:      TargetQ4KM,
		OutputName:  "win-direct",
		OutputDir:   we.outDir,
		CleanupTemp: true,
	})
	if err != nil {
		t.Fatalf("StartExport torch direct failed: %v", err)
	}
	we.waitHeavyDone(t)

	if len(seenSpecs) != 2 {
		t.Fatalf("expected 2 steps (convert + quantize), got %d: %+v", len(seenSpecs), seenSpecs)
	}
	if seenSpecs[0].Cmd != we.torchPython || seenSpecs[0].Args[0] != we.convertScript || seenSpecs[0].Args[1] != we.hfModelDir {
		t.Fatalf("unexpected step 0 (convert): %+v", seenSpecs[0])
	}
	if seenSpecs[1].Cmd != we.llamaQuantizeExe || seenSpecs[1].Args[0] != tempF16 || seenSpecs[1].Args[2] != "Q4_K_M" {
		t.Fatalf("unexpected step 1 (quantize): %+v", seenSpecs[1])
	}

	jobs, err := we.svc.ListJobs()
	if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "completed" {
		t.Fatalf("unexpected export jobs: err=%v jobs=%+v", err, jobs)
	}
}

func TestStartExport_TorchWithAdapterRunsFuseConvertQuantize(t *testing.T) {
	we := newWindowsExportTestEnv(t)

	var (
		mu        sync.Mutex
		seenSpecs []task.ProcessSpec
		tempHFDir string
		tempF16   string
	)
	we.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		mu.Lock()
		step := len(seenSpecs)
		seenSpecs = append(seenSpecs, spec)
		mu.Unlock()
		switch step {
		case 0:
			tempHFDir = flagValue(spec.Args, "--save-path")
			createFile(t, filepath.Join(tempHFDir, "model.safetensors"), "fused-fp16")
			onLine("stdout", `{"event":"progress","progress":0.6,"message":"saving"}`)
		case 1:
			tempF16 = flagValue(spec.Args, "--outfile")
			createFile(t, tempF16, "f16-gguf")
		case 2:
			createFile(t, spec.Args[1], "q8-gguf")
		}
		return nil
	}

	jobID, err := we.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: we.hfModelID,
		AdapterID:   we.peftAdapterID,
		Checkpoint:  "checkpoints/step-50",
		Target:      TargetQ80,
		OutputName:  "win-fused",
		OutputDir:   we.outDir,
		CleanupTemp: true,
	})
	if err != nil {
		t.Fatalf("StartExport torch with adapter failed: %v", err)
	}
	we.waitHeavyDone(t)

	if len(seenSpecs) != 3 {
		t.Fatalf("expected 3 steps (torch_fuse + convert + quantize), got %d: %+v", len(seenSpecs), seenSpecs)
	}
	if seenSpecs[0].Cmd != we.torchPython || filepath.Base(seenSpecs[0].Args[0]) != "torch_fuse_helper.py" {
		t.Fatalf("unexpected step 0 (torch_fuse_helper): %+v", seenSpecs[0])
	}
	if flagValue(seenSpecs[0].Args, "--model") != we.hfModelDir || flagValue(seenSpecs[0].Args, "--adapter-path") == "" {
		t.Fatalf("missing --model or --adapter-path in torch_fuse args: %v", seenSpecs[0].Args)
	}
	if seenSpecs[1].Cmd != we.torchPython || seenSpecs[1].Args[0] != we.convertScript || seenSpecs[1].Args[1] != tempHFDir {
		t.Fatalf("unexpected step 1 (convert): %+v", seenSpecs[1])
	}
	if seenSpecs[2].Cmd != we.llamaQuantizeExe || seenSpecs[2].Args[0] != tempF16 || seenSpecs[2].Args[2] != "Q8_0" {
		t.Fatalf("unexpected step 2 (quantize): %+v", seenSpecs[2])
	}

	jobs, err := we.svc.ListJobs()
	if err != nil || len(jobs) != 1 || jobs[0].ID != jobID || jobs[0].Status != "completed" {
		t.Fatalf("unexpected export jobs: err=%v jobs=%+v", err, jobs)
	}
}

func TestStartExport_TorchMissingConvertScriptReturnsWindowsGuidance(t *testing.T) {
	we := newWindowsExportTestEnv(t)
	we.svc.detectEnvFn = func(context.Context) (env.Status, error) {
		return env.Status{
			Backend:           "torch",
			Provider:          "cuda",
			RuntimeVenvReady:  true,
			GGUFVenvReady:     true,
			LlamaQuantizePath: we.llamaQuantizeExe,
			ConvertScriptPath: filepath.Join(we.home, "missing", "convert_hf_to_gguf.py"),
		}, nil
	}

	_, err := we.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: we.hfModelID,
		Target:      TargetF16,
		OutputDir:   we.outDir,
	})
	if err == nil {
		t.Fatal("expected error when convert_hf_to_gguf.py is missing on torch backend")
	}
	msg := err.Error()
	if !strings.Contains(msg, "补齐 GGUF 依赖") {
		t.Fatalf("expected Windows guidance mentioning 补齐 GGUF 依赖, got: %q", msg)
	}
	if strings.Contains(strings.ToLower(msg), "brew install") {
		t.Fatalf("Windows guidance must not mention brew install, got: %q", msg)
	}
}

func TestStartExport_TorchMissingLlamaQuantizeDistinguishesFromScript(t *testing.T) {
	we := newWindowsExportTestEnv(t)
	we.svc.detectEnvFn = func(context.Context) (env.Status, error) {
		return env.Status{
			Backend:           "torch",
			Provider:          "cuda",
			RuntimeVenvReady:  true,
			GGUFVenvReady:     true,
			LlamaQuantizePath: filepath.Join(we.home, "missing", "llama-quantize.exe"),
			ConvertScriptPath: we.convertScript,
		}, nil
	}

	_, err := we.svc.StartExport(context.Background(), ExportRequest{
		BaseModelID: we.hfModelID,
		Target:      TargetQ4KM,
		OutputDir:   we.outDir,
	})
	if err == nil {
		t.Fatal("expected error when llama-quantize.exe is missing on torch backend")
	}
	msg := err.Error()
	if strings.Contains(msg, "补齐 GGUF 依赖") {
		t.Fatalf("missing llama-quantize.exe must not claim 补齐 GGUF 依赖 installs it: %q", msg)
	}
	if !strings.Contains(msg, "custom_llama_cpp_dir") || !strings.Contains(msg, "官方") {
		t.Fatalf("expected official release + custom_llama_cpp_dir guidance, got: %q", msg)
	}
}
