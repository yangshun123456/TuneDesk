package model

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/errorsx"
)

func TestPresetsForBackend(t *testing.T) {
	mlxPresets := PresetsForBackend("mlx")
	defPresets := DefaultPresets()
	if len(mlxPresets) != len(defPresets) || len(mlxPresets) == 0 {
		t.Fatalf("PresetsForBackend(mlx) len=%d, want %d", len(mlxPresets), len(defPresets))
	}
	for i, p := range mlxPresets {
		if !strings.HasPrefix(p.RepoID, "mlx-community/") {
			t.Errorf("mlx preset[%d] RepoID=%q, want mlx-community/ prefix", i, p.RepoID)
		}
		if p.RepoID != defPresets[i].RepoID {
			t.Errorf("mlx preset[%d] RepoID=%q, want %q", i, p.RepoID, defPresets[i].RepoID)
		}
	}

	// 返回值必须为独立副本，修改不应污染全局切片。
	mlxPresets[0].Tags[0] = "mutated"
	if DefaultPresets()[0].Tags[0] == "mutated" {
		t.Fatal("PresetsForBackend(mlx) must return a defensive copy")
	}

	torchPresets := PresetsForBackend("torch")
	if len(torchPresets) == 0 {
		t.Fatal("expected non-empty torch presets")
	}
	var has05B, has15B bool
	for _, p := range torchPresets {
		if strings.HasPrefix(strings.ToLower(p.RepoID), "mlx-community/") {
			t.Errorf("torch preset must not use mlx-community repo: %q", p.RepoID)
		}
		if p.Title == "" || p.Description == "" || p.MinMemGB <= 0 {
			t.Errorf("incomplete torch preset metadata: %+v", p)
		}
		if p.RepoID == "Qwen/Qwen2.5-0.5B-Instruct" {
			has05B = true
		}
		if p.RepoID == "Qwen/Qwen2.5-1.5B-Instruct" {
			has15B = true
		}
	}
	if !has05B || !has15B {
		t.Fatalf("torch presets must include Qwen/Qwen2.5-0.5B-Instruct and 1.5B, got: %+v", torchPresets)
	}
}

func TestDetectModelFormat(t *testing.T) {
	t.Run("mlx quantization config json", func(t *testing.T) {
		dir := t.TempDir()
		mustWriteFile(t, filepath.Join(dir, "config.json"), []byte(`{"model_type":"qwen2","quantization":{"bits":4,"group_size":64}}`))
		if got := DetectModelFormat(dir, "local/custom-qwen"); got != FormatMLX {
			t.Fatalf("DetectModelFormat = %q, want %q", got, FormatMLX)
		}
	})

	t.Run("mlx repo prefix without config", func(t *testing.T) {
		if got := DetectModelFormat(t.TempDir(), "mlx-community/Qwen2.5-0.5B-Instruct-4bit"); got != FormatMLX {
			t.Fatalf("DetectModelFormat = %q, want %q", got, FormatMLX)
		}
	})

	t.Run("mlx marker in config json", func(t *testing.T) {
		dir := t.TempDir()
		mustWriteFile(t, filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama","mlx":{"version":"0.22"}}`))
		if got := DetectModelFormat(dir, "local/llama"); got != FormatMLX {
			t.Fatalf("DetectModelFormat = %q, want %q", got, FormatMLX)
		}
	})

	t.Run("standard hf bfloat16 config json", func(t *testing.T) {
		dir := t.TempDir()
		mustWriteFile(t, filepath.Join(dir, "config.json"), []byte(`{"model_type":"qwen2","torch_dtype":"bfloat16"}`))
		if got := DetectModelFormat(dir, "Qwen/Qwen2.5-0.5B-Instruct"); got != FormatHF {
			t.Fatalf("DetectModelFormat = %q, want %q", got, FormatHF)
		}
	})

	t.Run("hf bitsandbytes quantization_config is still hf", func(t *testing.T) {
		dir := t.TempDir()
		mustWriteFile(t, filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true}}`))
		if got := DetectModelFormat(dir, "unsloth/llama-3-bnb-4bit"); got != FormatHF {
			t.Fatalf("DetectModelFormat = %q, want %q", got, FormatHF)
		}
	})
}

func TestStartConvert_RejectsTorchBackend(t *testing.T) {
	svc, _, _, _, tasks, _ := newTestFixture(t)
	svc.backendFn = func() string { return "torch" }

	srcDir := filepath.Join(t.TempDir(), "hf-src")
	dstDir := filepath.Join(t.TempDir(), "mlx-dst")
	makeFakeValidModelDir(t, srcDir, "qwen2", 0, true)

	_, err := svc.StartConvert(context.Background(), ConvertRequest{
		SourcePath: srcDir,
		OutputDir:  dstDir,
		Quantize:   true,
		QBits:      4,
	})
	if err == nil {
		t.Fatal("expected StartConvert to fail on torch backend")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if !strings.Contains(appErr.UserMessage, "macOS") || !strings.Contains(appErr.UserMessage, "MLX") {
		t.Errorf("expected friendly macOS-only MLX error message, got %q", appErr.UserMessage)
	}
	if tasks.Active() != nil {
		t.Fatal("heavy lock must not be acquired on rejected torch StartConvert")
	}
}
