package env

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestBuildASRVenvCmds(t *testing.T) {
	venvDir := "/tmp/runtime/asr-venv"
	cmds := BuildASRVenvCmds("uv", venvDir, "tsinghua", "https://py-mirror.example", nil)
	if len(cmds) != 2 {
		t.Fatalf("len(cmds) = %d, want 2", len(cmds))
	}
	if !slices.Equal(cmds[0].Args, []string{"venv", "--python", defaultPythonVersion, venvDir}) {
		t.Fatalf("unexpected venv args: %v", cmds[0].Args)
	}
	if !envHas(cmds[0].Env, "UV_PYTHON_INSTALL_MIRROR", "https://py-mirror.example") {
		t.Fatalf("missing UV_PYTHON_INSTALL_MIRROR in %v", cmds[0].Env)
	}
	if !hasFlagValue(cmds[1].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua mirror on ASR install: %v", cmds[1].Args)
	}
	if !slices.Contains(cmds[1].Args, "faster-whisper") {
		t.Fatalf("expected faster-whisper in %v", cmds[1].Args)
	}

	defCmds := BuildASRVenvCmds("uv", venvDir, "default", "", nil)
	if slices.Contains(defCmds[1].Args, TsinghuaPyPIIndexURL) {
		t.Fatalf("did not expect tsinghua mirror for default: %v", defCmds[1].Args)
	}
}

func TestBuildTTSVenvCmds(t *testing.T) {
	venvDir := "/tmp/runtime/tts-venv"
	cmds := BuildTTSVenvCmds("uv", venvDir, "tsinghua", "", nil)
	if len(cmds) != 2 {
		t.Fatalf("len(cmds) = %d, want 2", len(cmds))
	}
	if !hasFlagValue(cmds[1].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua mirror on TTS install: %v", cmds[1].Args)
	}
	for _, pkg := range []string{"kokoro>=0.9.4", "misaki[zh]", "soundfile", "torch"} {
		if !slices.Contains(cmds[1].Args, pkg) {
			t.Fatalf("expected standalone argv pkg %q in %v", pkg, cmds[1].Args)
		}
	}
}

func TestBuildVLMVenvCmds(t *testing.T) {
	venvDir := "/tmp/runtime/vlm-venv"
	cmds := BuildVLMVenvCmds("uv", venvDir, "tsinghua", "", nil)
	if len(cmds) != 2 {
		t.Fatalf("len(cmds) = %d, want 2", len(cmds))
	}
	if !hasFlagValue(cmds[1].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua mirror on VLM install: %v", cmds[1].Args)
	}
	for _, pkg := range []string{"mlx-vlm", "pillow", "transformers"} {
		if !slices.Contains(cmds[1].Args, pkg) {
			t.Fatalf("expected %q in %v", pkg, cmds[1].Args)
		}
	}
}

func TestBuildTorchPillowCmds(t *testing.T) {
	venvDir := `C:\Users\demo\runtime\torch-venv`
	wantConstraints := `C:\Users\demo\runtime\torch-venv\torch_constraints.txt`
	cmds := BuildTorchPillowCmds("uv.exe", venvDir, "tsinghua", "", nil)
	if len(cmds) != 1 {
		t.Fatalf("len(cmds) = %d, want 1", len(cmds))
	}
	if !hasFlagValue(cmds[0].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua index: %v", cmds[0].Args)
	}
	if !hasFlagValue(cmds[0].Args, "-c", wantConstraints) {
		t.Fatalf("expected -c %q to protect GPU torch: %v", wantConstraints, cmds[0].Args)
	}
	if !slices.Contains(cmds[0].Args, "pillow") {
		t.Fatalf("expected pillow in %v", cmds[0].Args)
	}
}

func TestFindEspeakNGForOS(t *testing.T) {
	dir := t.TempDir()
	fakeBin := filepath.Join(dir, "espeak-ng")
	if err := os.WriteFile(fakeBin, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	got := FindEspeakNGForOS("darwin", "", []string{dir})
	if got != fakeBin {
		t.Fatalf("FindEspeakNGForOS = %q, want %q", got, fakeBin)
	}
	if miss := FindEspeakNGForOS("darwin", "", []string{t.TempDir()}); miss != "" {
		t.Fatalf("expected empty when missing, got %q", miss)
	}

	winDir := t.TempDir()
	winBin := filepath.Join(winDir, "espeak-ng.exe")
	if err := os.WriteFile(winBin, []byte("exe"), 0o644); err != nil {
		t.Fatal(err)
	}
	if gotWin := FindEspeakNGForOS("windows", "", []string{winDir}); gotWin != winBin {
		t.Fatalf("FindEspeakNGForOS windows = %q, want %q", gotWin, winBin)
	}
}
