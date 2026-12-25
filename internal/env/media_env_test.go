package env

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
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

func TestBuildMLXAudioVenvCmds(t *testing.T) {
	venvDir := "/tmp/runtime/mlx-audio-venv"
	cmds := BuildMLXAudioVenvCmds("uv", venvDir, "tsinghua", "", nil)
	if len(cmds) != 2 {
		t.Fatalf("len(cmds) = %d, want 2", len(cmds))
	}
	if !hasFlagValue(cmds[1].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua mirror: %v", cmds[1].Args)
	}
	for _, pkg := range []string{"mlx-audio", "soundfile", "av"} {
		if !slices.Contains(cmds[1].Args, pkg) {
			t.Fatalf("expected pkg %q in %v", pkg, cmds[1].Args)
		}
	}
}

func TestBuildQwenAudioVenvCmds(t *testing.T) {
	// Windows CUDA 12.6
	winDir := `C:\Users\demo\runtime\qwen-audio-venv`
	winCmds := BuildQwenAudioVenvCmds("windows", "uv.exe", winDir, "cuda", "12.6", "tsinghua", "", "", nil)
	if len(winCmds) != 3 {
		t.Fatalf("windows cuda len(cmds) = %d, want 3", len(winCmds))
	}
	if !hasFlagValue(winCmds[1].Args, "--index-url", TorchIndexCUDA126) {
		t.Fatalf("expected CUDA126 index in step 1: %v", winCmds[1].Args)
	}
	for _, pkg := range []string{"torch", "torchaudio"} {
		if !slices.Contains(winCmds[1].Args, pkg) {
			t.Fatalf("expected %q in step 1: %v", pkg, winCmds[1].Args)
		}
	}
	if !hasFlagValue(winCmds[2].Args, "-c", winDir+`\torch_constraints.txt`) {
		t.Fatalf("expected -c constraints in step 2: %v", winCmds[2].Args)
	}
	if !hasFlagValue(winCmds[2].Args, "--override", winDir+`\overrides.txt`) {
		t.Fatalf("expected --override overrides in step 2: %v", winCmds[2].Args)
	}
	for _, pkg := range []string{"qwen-asr", "qwen-tts", "av"} {
		if !slices.Contains(winCmds[2].Args, pkg) {
			t.Fatalf("expected %q in step 2: %v", pkg, winCmds[2].Args)
		}
	}

	// Windows CPU
	cpuCmds := BuildQwenAudioVenvCmds("windows", "uv.exe", winDir, "cpu", "", "default", "", "", nil)
	if !hasFlagValue(cpuCmds[1].Args, "--index-url", TorchIndexCPU) {
		t.Fatalf("expected CPU index in step 1: %v", cpuCmds[1].Args)
	}

	// macOS HF fallback
	macDir := "/tmp/runtime/qwen-audio-venv"
	macCmds := BuildQwenAudioVenvCmds("darwin", "uv", macDir, "mps", "", "tsinghua", "", "", nil)
	if len(macCmds) != 3 {
		t.Fatalf("darwin len(cmds) = %d, want 3", len(macCmds))
	}
	if !hasFlagValue(macCmds[1].Args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua mirror on macOS step 1: %v", macCmds[1].Args)
	}
	if !hasFlagValue(macCmds[2].Args, "--override", macDir+"/overrides.txt") {
		t.Fatalf("expected --override on macOS step 2: %v", macCmds[2].Args)
	}
}

func TestQwenAudioOverridesAndConstraints(t *testing.T) {
	dir := t.TempDir()
	ovPath := filepath.Join(dir, "overrides.txt")
	if err := WriteQwenAudioOverridesFile(ovPath); err != nil {
		t.Fatalf("WriteQwenAudioOverridesFile: %v", err)
	}
	ovBytes, err := os.ReadFile(ovPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(ovBytes) != "transformers==4.57.6\n" {
		t.Fatalf("overrides = %q, want %q", string(ovBytes), "transformers==4.57.6\n")
	}

	cPath := filepath.Join(dir, "torch_constraints.txt")
	if err := WriteQwenTorchConstraintsFile(cPath, "2.6.0", "2.6.0"); err != nil {
		t.Fatalf("WriteQwenTorchConstraintsFile: %v", err)
	}
	cBytes, err := os.ReadFile(cPath)
	if err != nil {
		t.Fatal(err)
	}
	got := string(cBytes)
	if !strings.Contains(got, "torch==2.6.0\n") || !strings.Contains(got, "torchaudio==2.6.0\n") {
		t.Fatalf("unexpected constraints content: %q", got)
	}
	if err := WriteQwenTorchConstraintsFile(cPath, "2.6.0\n--extra-index-url evil", "2.6.0"); err == nil {
		t.Fatal("expected invalid version string to fail")
	}
}

func TestQwenAudioProviderMismatchDetection(t *testing.T) {
	nvidiaGPUs := []GPUInfo{{Index: 0, Name: "RTX 4070", Vendor: "nvidia", CUDAVersion: "12.6"}}
	amdGPUs := []GPUInfo{{Index: 0, Name: "RX 6750 GRE", Vendor: "amd"}}

	if !computeQwenAudioMismatch("windows", "cpu", nvidiaGPUs) {
		t.Fatal("expected mismatch when cpu installed with nvidia GPU")
	}
	if !computeQwenAudioMismatch("windows", "cuda", amdGPUs) {
		t.Fatal("expected mismatch when cuda installed without nvidia GPU")
	}
	if computeQwenAudioMismatch("windows", "cuda", nvidiaGPUs) {
		t.Fatal("did not expect mismatch when cuda matches nvidia GPU")
	}
	if computeQwenAudioMismatch("darwin", "mps", nil) {
		t.Fatal("did not expect mismatch on darwin")
	}
}

func TestEnsureMLXAudioVenvRejectsWindows(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	svc := NewService(paths, config.NewStore(paths), config.TokenStore{}, nil)
	svc.goos = "windows"
	if err := svc.EnsureMLXAudioVenv(context.Background(), "tsinghua", nil); err == nil {
		t.Fatal("expected windows EnsureMLXAudioVenv to return error")
	}
}

func TestEnsureQwenAudioVenvSwitchesProviderEvenWhenPythonExists(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	// 预先放置一个 fake python 与旧 provider_state.json (cpu)
	pyPath := filepath.Join(paths.QwenAudioVenvDir, "Scripts", "python.exe")
	if err := os.MkdirAll(filepath.Dir(pyPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pyPath, []byte("exe"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := writeProviderState(paths.QwenAudioVenvDir, "cpu", "2.6.0"); err != nil {
		t.Fatal(err)
	}
	fakeUV := filepath.Join(tmp, "uv.exe")
	if err := os.WriteFile(fakeUV, []byte("uv"), 0o755); err != nil {
		t.Fatal(err)
	}

	settings := config.NewStore(paths)
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = fakeUV
	if err := settings.Save(cfg); err != nil {
		t.Fatal(err)
	}

	svc := NewService(paths, settings, config.TokenStore{}, nil)
	svc.goos = "windows"
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{FreeDiskBytes: 50 * 1024 * 1024 * 1024}, nil
	}
	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{{Index: 0, Name: "RTX 4070", Vendor: "nvidia", CUDAVersion: "12.6"}}
	}

	var specs []task.ProcessSpec
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		specs = append(specs, spec)
		if slices.Contains(spec.Args, "-c") && strings.Contains(strings.Join(spec.Args, " "), "torchaudio") {
			onLine("stdout", `{"torch":"2.6.0","torchaudio":"2.6.0","cuda_available":true}`)
		}
		return nil
	}

	if err := svc.EnsureQwenAudioVenv(context.Background(), "tsinghua", nil); err != nil {
		t.Fatalf("EnsureQwenAudioVenv failed: %v", err)
	}

	sawVenvRebuild := false
	sawCudaInstall := false
	sawPipOverride := false
	for _, sp := range specs {
		if len(sp.Args) >= 2 && sp.Args[0] == "venv" {
			sawVenvRebuild = true
		}
		if hasFlagValue(sp.Args, "--index-url", TorchIndexCUDA126) && slices.Contains(sp.Args, "torch") && slices.Contains(sp.Args, "torchaudio") {
			sawCudaInstall = true
		}
		if hasFlagValue(sp.Args, "--override", filepath.Join(paths.QwenAudioVenvDir, "overrides.txt")) && slices.Contains(sp.Args, "qwen-asr") && slices.Contains(sp.Args, "qwen-tts") {
			sawPipOverride = true
		}
	}
	if !sawVenvRebuild {
		t.Fatalf("expected clean venv rebuild on cpu->cuda switch, specs=%+v", specs)
	}
	if !sawCudaInstall {
		t.Fatalf("expected step 1 CUDA torch+torchaudio reinstall even though python.exe exists, specs=%+v", specs)
	}
	if !sawPipOverride {
		t.Fatalf("expected step 2 qwen-asr/qwen-tts install with --override, specs=%+v", specs)
	}
	st, ok := readProviderState(paths.QwenAudioVenvDir)
	if !ok || st.Provider != "cuda" || st.CUDAAvailable == nil || !*st.CUDAAvailable {
		t.Fatalf("expected updated provider_state=cuda with cuda_available=true, got ok=%v st=%+v", ok, st)
	}

	// 验证 CUDA 不可用时写入 cuda_available=false，且 readProviderState 正确回读
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		if slices.Contains(spec.Args, "-c") && strings.Contains(strings.Join(spec.Args, " "), "torchaudio") {
			onLine("stdout", `{"torch":"2.6.0","torchaudio":"2.6.0","cuda_available":false}`)
		}
		return nil
	}
	if err := svc.EnsureQwenAudioVenv(context.Background(), "tsinghua", nil); err != nil {
		t.Fatalf("EnsureQwenAudioVenv cuda_available=false failed: %v", err)
	}
	st2, ok2 := readProviderState(paths.QwenAudioVenvDir)
	if !ok2 || st2.CUDAAvailable == nil || *st2.CUDAAvailable {
		t.Fatalf("expected cuda_available=false persisted, got ok=%v st=%+v", ok2, st2)
	}
}
