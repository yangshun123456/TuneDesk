package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"mlx-workbench/internal/env"
	"mlx-workbench/internal/model"
	"mlx-workbench/internal/task"
)

func setupTorchAdapterTestEnv(t *testing.T) (*testEnv, string) {
	t.Helper()
	te := setupTestEnv(t)

	torchPy := env.VenvPythonPathForOS(runtime.GOOS, te.paths.TorchVenvDir)
	if err := os.MkdirAll(filepath.Dir(torchPy), 0o755); err != nil {
		t.Fatalf("mkdir torch python dir: %v", err)
	}
	if err := os.WriteFile(torchPy, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write fake torch python: %v", err)
	}

	te.svc.backendFn = func() string { return "torch" }
	te.svc.runtimePythonFn = func() string { return torchPy }
	te.svc.detectEnvFn = func(context.Context) (env.Status, error) {
		return env.Status{
			Backend:     "torch",
			Provider:    "cuda",
			SelectedGPU: &env.GPUInfo{Index: 1, Name: "NVIDIA RTX 4090"},
		}, nil
	}
	return te, torchPy
}

func makePEFTAdapterDir(t *testing.T, parent, name string) string {
	t.Helper()
	dir := filepath.Join(parent, name)
	writeFile(t, filepath.Join(dir, "adapter_config.json"), `{"peft_type":"LORA","r":16}`)
	writeFile(t, filepath.Join(dir, "adapter_model.safetensors"), "root-final-peft")
	writeFile(t, filepath.Join(dir, "checkpoints", "step-50", "adapter_config.json"), `{"peft_type":"LORA","r":16}`)
	writeFile(t, filepath.Join(dir, "checkpoints", "step-50", "adapter_model.safetensors"), "step-50-peft-w")
	writeFile(t, filepath.Join(dir, "checkpoints", "step-100", "adapter_config.json"), `{"peft_type":"LORA","r":16}`)
	writeFile(t, filepath.Join(dir, "checkpoints", "step-100", "adapter_model.safetensors"), "step-100-peft-weights")
	return dir
}

func TestList_ScanPEFTCheckpointsAndFormat(t *testing.T) {
	te, _ := setupTorchAdapterTestEnv(t)
	peftDir := makePEFTAdapterDir(t, t.TempDir(), "peft-lora")

	rec, err := te.svc.ImportExternal("PEFT测试", te.baseID, peftDir, "torch lora")
	if err != nil {
		t.Fatalf("ImportExternal PEFT failed: %v", err)
	}
	if rec.Format != "peft" {
		t.Fatalf("Format = %q, want %q", rec.Format, "peft")
	}
	if rec.BestCheckpoint != "adapter_model.safetensors" {
		t.Fatalf("BestCheckpoint = %q, want adapter_model.safetensors", rec.BestCheckpoint)
	}
	if len(rec.Checkpoints) != 3 {
		t.Fatalf("expected 3 PEFT checkpoints, got %d: %+v", len(rec.Checkpoints), rec.Checkpoints)
	}

	want := []struct {
		name    string
		step    int
		isFinal bool
	}{
		{"checkpoints/step-50", 50, false},
		{"checkpoints/step-100", 100, false},
		{"adapter_model.safetensors", 0, true},
	}
	for i, w := range want {
		got := rec.Checkpoints[i]
		if got.Filename != w.name || got.Step != w.step || got.IsFinal != w.isFinal || got.SizeBytes <= 0 {
			t.Fatalf("checkpoint[%d] mismatch: got=%+v want=%+v", i, got, w)
		}
	}

	// 同时验证 MLX 目录 Format == "mlx"。
	mlxDir := makeAdapterDir(t, t.TempDir(), "mlx-lora", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "mlx-final",
	})
	mlxRec, err := te.svc.ImportExternal("MLX测试", te.baseID, mlxDir, "")
	if err != nil {
		t.Fatalf("ImportExternal MLX failed: %v", err)
	}
	if mlxRec.Format != "mlx" {
		t.Fatalf("MLX Format = %q, want %q", mlxRec.Format, "mlx")
	}
}

func TestStageCheckpointDir_PEFTCopiesWithoutSymlinks(t *testing.T) {
	peftDir := makePEFTAdapterDir(t, t.TempDir(), "peft-stage")

	staged, cleanup, err := StageCheckpointDir(peftDir, "checkpoints/step-50")
	if err != nil {
		t.Fatalf("StageCheckpointDir PEFT step-50 failed: %v", err)
	}
	defer cleanup()

	if staged == filepath.Clean(peftDir) {
		t.Fatal("expected isolated temp dir for PEFT step checkpoint")
	}
	for _, fname := range []string{"adapter_config.json", "adapter_model.safetensors"} {
		p := filepath.Join(staged, fname)
		info, err := os.Lstat(p)
		if err != nil {
			t.Fatalf("expected staged file %s: %v", fname, err)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			t.Fatalf("staged PEFT file %s must be a copied regular file, not a symlink", fname)
		}
		if !info.Mode().IsRegular() || info.Size() <= 0 {
			t.Fatalf("staged PEFT file %s is invalid: %v", fname, info.Mode())
		}
	}
	gotWeights, err := os.ReadFile(filepath.Join(staged, "adapter_model.safetensors"))
	if err != nil || string(gotWeights) != "step-50-peft-w" {
		t.Fatalf("unexpected staged weights content: err=%v content=%q", err, string(gotWeights))
	}

	cleanup()
	if _, err := os.Stat(staged); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected temp staged dir removed after cleanup, err=%v", err)
	}

	// 拒绝非法路径穿越。
	if _, _, err := StageCheckpointDir(peftDir, "checkpoints/../step-50"); err == nil {
		t.Fatal("expected traversal rejection for PEFT checkpoint")
	}
}

func TestStartFuse_TorchBackendRoutesToHelperAndRecordsHF(t *testing.T) {
	te, torchPy := setupTorchAdapterTestEnv(t)
	peftDir := makePEFTAdapterDir(t, t.TempDir(), "peft-fuse")
	rec, err := te.svc.ImportExternal("Torch融合测试", te.baseID, peftDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	outDir := filepath.Join(t.TempDir(), "fused-hf-model")
	var (
		mu       sync.Mutex
		gotSpec  task.ProcessSpec
		stagedOK bool
	)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		mu.Lock()
		gotSpec = spec
		mu.Unlock()

		var adapterArg string
		for i := 0; i < len(spec.Args)-1; i++ {
			if spec.Args[i] == "--adapter-path" {
				adapterArg = spec.Args[i+1]
				break
			}
		}
		if adapterArg != "" {
			if info, err := os.Lstat(filepath.Join(adapterArg, "adapter_model.safetensors")); err == nil && info.Mode()&os.ModeSymlink == 0 {
				mu.Lock()
				stagedOK = true
				mu.Unlock()
			}
		}

		writeFile(t, filepath.Join(outDir, "config.json"), `{"model_type":"qwen2"}`)
		writeFile(t, filepath.Join(outDir, "tokenizer.json"), `{}`)
		writeFile(t, filepath.Join(outDir, "model.safetensors"), "fused-hf-weights")
		onLine("stdout", `{"event":"progress","progress":0.5,"message":"merging"}`)
		onLine("stdout", `{"event":"done","save_path":"`+filepath.ToSlash(outDir)+`"}`)
		return nil
	}

	jobID, err := te.svc.StartFuse(context.Background(), FuseRequest{
		BaseModelID: te.baseID,
		AdapterID:   rec.ID,
		Checkpoint:  "checkpoints/step-100",
		OutputDir:   outDir,
		OutputName:  "Qwen-Torch-Fused",
		Dequantize:  true,
	})
	if err != nil {
		t.Fatalf("StartFuse torch failed: %v", err)
	}
	waitHeavyIdle(t, te.tasks)

	if gotSpec.Cmd != torchPy {
		t.Fatalf("Cmd = %q, want %q", gotSpec.Cmd, torchPy)
	}
	if len(gotSpec.Args) == 0 || filepath.Base(gotSpec.Args[0]) != "torch_fuse_helper.py" {
		t.Fatalf("expected torch_fuse_helper.py as first arg, got %v", gotSpec.Args)
	}
	joined := strings.Join(gotSpec.Args, " ")
	for _, want := range []string{"--model " + te.baseDir, "--adapter-path ", "--save-path " + outDir} {
		if !strings.Contains(joined, want) {
			t.Fatalf("expected fuse args to contain %q, got %v", want, gotSpec.Args)
		}
	}
	if strings.Contains(joined, "--dequantize") {
		t.Fatalf("torch_fuse_helper.py does not accept --dequantize, got %v", gotSpec.Args)
	}
	if !stagedOK {
		t.Fatal("expected staged PEFT checkpoint to be copied regular files without symlinks")
	}

	var kind, targetFormat, status, outPath string
	if err := te.database.SQL().QueryRow(
		`SELECT kind, target_format, status, output_path FROM export_jobs WHERE id = ?`,
		jobID,
	).Scan(&kind, &targetFormat, &status, &outPath); err != nil {
		t.Fatalf("query export_jobs failed: %v", err)
	}
	if kind != "fuse" || targetFormat != "hf" || status != "completed" || outPath != outDir {
		t.Fatalf("unexpected export_jobs row: kind=%q target_format=%q status=%q outPath=%q", kind, targetFormat, status, outPath)
	}

	var source string
	if err := te.database.SQL().QueryRow(
		`SELECT source FROM models WHERE local_path = ?`,
		outDir,
	).Scan(&source); err != nil {
		t.Fatalf("expected fused model registered in models table: %v", err)
	}
	if source != model.SourceFused {
		t.Fatalf("source = %q, want %q", source, model.SourceFused)
	}
}

func TestCompareBaseVsLoRA_TorchBackendPassesFlagsSequentially(t *testing.T) {
	te, torchPy := setupTorchAdapterTestEnv(t)
	peftDir := makePEFTAdapterDir(t, t.TempDir(), "peft-cmp")
	rec, err := te.svc.ImportExternal("Torch对比测试", te.baseID, peftDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	var (
		mu          sync.Mutex
		calls       []task.ProcessSpec
		stages      []string
		inFlight    int32
		maxInFlight int32
	)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		cur := atomic.AddInt32(&inFlight, 1)
		defer atomic.AddInt32(&inFlight, -1)
		mu.Lock()
		if cur > maxInFlight {
			maxInFlight = cur
		}
		calls = append(calls, spec)
		idx := len(calls)
		mu.Unlock()

		payload := map[string]any{
			"event":       "result",
			"text":        "torch-base",
			"reasoning":   "",
			"duration_ms": 100,
			"tok_per_sec": 20.0,
		}
		if idx == 2 {
			payload["text"] = "torch-adapter"
		}
		b, _ := json.Marshal(payload)
		onLine("stdout", string(b))
		return nil
	}

	res, err := te.svc.CompareBaseVsLoRA(context.Background(), CompareRequest{
		BaseModelID: te.baseID,
		AdapterID:   rec.ID,
		Checkpoint:  "checkpoints/step-50",
		Prompt:      "你好",
		Temperature: 0.2,
		MaxTokens:   128,
	}, func(stage string) {
		mu.Lock()
		stages = append(stages, stage)
		mu.Unlock()
	})
	if err != nil {
		t.Fatalf("CompareBaseVsLoRA torch failed: %v", err)
	}
	if maxInFlight != 1 {
		t.Fatalf("expected strict sequential execution, maxInFlight=%d", maxInFlight)
	}
	if !reflect.DeepEqual(stages, []string{StageBase, StageAdapter}) {
		t.Fatalf("unexpected stages: %v", stages)
	}
	if len(calls) != 2 {
		t.Fatalf("expected 2 sequential calls, got %d", len(calls))
	}
	for i, spec := range calls {
		if spec.Cmd != torchPy {
			t.Fatalf("call[%d] Cmd = %q, want %q", i, spec.Cmd, torchPy)
		}
		joined := strings.Join(spec.Args, " ")
		for _, want := range []string{"--backend=torch", "--provider=cuda", "--gpu-index=1"} {
			if !strings.Contains(joined, want) {
				t.Fatalf("call[%d] missing %q in %v", i, want, spec.Args)
			}
		}
	}
	if res.BaseText != "torch-base" || res.AdapterText != "torch-adapter" {
		t.Fatalf("unexpected compare result: %+v", res)
	}
}

func TestDeleteCheckpoint_PEFTRejectsSymlinkedCheckpointsDir(t *testing.T) {
	te, _ := setupTorchAdapterTestEnv(t)

	// 1. 正常 PEFT step 目录可删除，不影响其他检查点。
	peftDir := makePEFTAdapterDir(t, t.TempDir(), "peft-del-normal")
	rec, err := te.svc.ImportExternal("PEFT正常删除", te.baseID, peftDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}
	if err := te.svc.DeleteCheckpoint(rec.ID, "checkpoints/step-50"); err != nil {
		t.Fatalf("DeleteCheckpoint normal step-50 failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(peftDir, "checkpoints", "step-50")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected step-50 removed, stat err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(peftDir, "checkpoints", "step-100")); err != nil {
		t.Fatalf("expected step-100 intact: %v", err)
	}

	// 2. 若 <adapterDir>/checkpoints 本身是软链接指向外部目录，必须拒绝删除且保留外部目录。
	outsideDir := filepath.Join(t.TempDir(), "outside-checkpoints")
	writeFile(t, filepath.Join(outsideDir, "step-50", "adapter_config.json"), `{"peft_type":"LORA"}`)
	writeFile(t, filepath.Join(outsideDir, "step-50", "adapter_model.safetensors"), "keep-outside")

	symAdapterDir := filepath.Join(t.TempDir(), "peft-del-symlink")
	writeFile(t, filepath.Join(symAdapterDir, "adapter_config.json"), `{"peft_type":"LORA"}`)
	writeFile(t, filepath.Join(symAdapterDir, "adapter_model.safetensors"), "root-peft")
	if err := os.Symlink(outsideDir, filepath.Join(symAdapterDir, "checkpoints")); err != nil {
		t.Skipf("os.Symlink unavailable in current environment: %v", err)
	}

	symRec, err := te.svc.ImportExternal("PEFT软链防御", te.baseID, symAdapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal symlink adapter failed: %v", err)
	}
	err = te.svc.DeleteCheckpoint(symRec.ID, "checkpoints/step-50")
	if err == nil {
		t.Fatal("expected DeleteCheckpoint to reject symlinked checkpoints directory")
	}
	if !strings.Contains(err.Error(), "软链接") {
		t.Fatalf("expected Chinese error mentioning 软链接, got: %v", err)
	}
	data, readErr := os.ReadFile(filepath.Join(outsideDir, "step-50", "adapter_model.safetensors"))
	if readErr != nil || string(data) != "keep-outside" {
		t.Fatalf("outside directory must remain intact: err=%v content=%q", readErr, string(data))
	}
}
