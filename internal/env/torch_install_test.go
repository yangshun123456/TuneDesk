package env

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

func TestResolveTorchIndexURL(t *testing.T) {
	cases := []struct {
		name        string
		provider    string
		cudaVersion string
		overrideURL string
		want        string
	}{
		{"cuda 12.8", "cuda", "12.8", "", TorchIndexCUDA128},
		{"cuda 12.9 maps to cu128", "cuda", "12.9", "", TorchIndexCUDA128},
		{"cuda 13.0 maps to cu128", "cuda", "13.0", "", TorchIndexCUDA128},
		{"cuda 12.6", "cuda", "12.6", "", TorchIndexCUDA126},
		{"cuda 12.7 maps to cu126", "cuda", "12.7", "", TorchIndexCUDA126},
		{"cuda 12.4", "cuda", "12.4", "", TorchIndexCUDA124},
		{"cuda 12.5 maps to cu124", "cuda", "12.5", "", TorchIndexCUDA124},
		{"cuda empty defaults to cu124", "cuda", "", "", TorchIndexCUDA124},
		{"cuda 11.8 falls back to cu124", "cuda", "11.8", "", TorchIndexCUDA124},
		{"xpu", "xpu", "", "", TorchIndexXPU},
		{"rocm default", "rocm", "", "", TorchIndexROCmWinDefault},
		{"directml default pypi", "directml", "", "", ""},
		{"cpu", "cpu", "", "", TorchIndexCPU},
		{"override wins cuda", "cuda", "12.8", "https://mirror.example/cu128", "https://mirror.example/cu128"},
		{"override wins rocm", "rocm", "", "https://mirror.example/rocm", "https://mirror.example/rocm"},
		{"override wins directml", "directml", "", "https://mirror.example/dml", "https://mirror.example/dml"},
		{"override wins cpu", "cpu", "", "https://mirror.example/cpu", "https://mirror.example/cpu"},
		{"override trimmed", "xpu", "", "  https://mirror.example/xpu  ", "https://mirror.example/xpu"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveTorchIndexURL(tc.provider, tc.cudaVersion, tc.overrideURL); got != tc.want {
				t.Fatalf("ResolveTorchIndexURL(%q, %q, %q) = %q, want %q", tc.provider, tc.cudaVersion, tc.overrideURL, got, tc.want)
			}
		})
	}
}

func TestBuildTorchVenvCmds_TwoStepMirrorSafety(t *testing.T) {
	venvDir := `C:\Users\demo\AppData\Local\MLXWorkbench\runtime\torch-venv`
	wantPython := `C:\Users\demo\AppData\Local\MLXWorkbench\runtime\torch-venv\Scripts\python.exe`
	wantConstraints := `C:\Users\demo\AppData\Local\MLXWorkbench\runtime\torch-venv\torch_constraints.txt`

	providers := []struct {
		provider      string
		cudaVersion   string
		wantTorchPkg  string
		wantIndexURL  string
		allowTsinghua bool
		wantBNB       bool
	}{
		{"cuda", "12.4", "torch", TorchIndexCUDA124, false, true},
		{"xpu", "", "torch", TorchIndexXPU, false, false},
		{"rocm", "", "torch", TorchIndexROCmWinDefault, false, false},
		{"directml", "", "torch-directml", TsinghuaPyPIIndexURL, true, false},
		{"cpu", "", "torch", TorchIndexCPU, false, false},
	}

	for _, tc := range providers {
		t.Run(tc.provider+"_tsinghua", func(t *testing.T) {
			cmds, err := BuildTorchVenvCmds("uv.exe", venvDir, tc.provider, tc.cudaVersion, "tsinghua", "https://py-mirror.example", "", nil)
			if err != nil {
				t.Fatalf("BuildTorchVenvCmds failed: %v", err)
			}
			if len(cmds) != 3 {
				t.Fatalf("len(cmds) = %d, want 3: %+v", len(cmds), cmds)
			}

			// Step 0: 创建虚拟环境
			if !slices.Equal(cmds[0].Args, []string{"venv", "--python", "3.12", venvDir}) {
				t.Fatalf("venv args = %v", cmds[0].Args)
			}
			if !envHas(cmds[0].Env, "UV_PYTHON_INSTALL_MIRROR", "https://py-mirror.example") {
				t.Fatalf("expected UV_PYTHON_INSTALL_MIRROR in env: %v", cmds[0].Env)
			}

			// Step 1: 安装 torch / torch-directml（GPU/CPU 专用源严禁使用清华 PyPI 镜像；directml 在清华源模式下走清华 PyPI）
			torchArgs := cmds[1].Args
			if !tc.allowTsinghua && slices.Contains(torchArgs, TsinghuaPyPIIndexURL) {
				t.Fatalf("torch step for %s must NEVER pass TsinghuaPyPIIndexURL: %v", tc.provider, torchArgs)
			}
			if !slices.Contains(torchArgs, wantPython) || !slices.Contains(torchArgs, tc.wantTorchPkg) {
				t.Fatalf("torch step missing python or pkg: %v", torchArgs)
			}
			if tc.wantIndexURL != "" {
				if !hasFlagValue(torchArgs, "--index-url", tc.wantIndexURL) {
					t.Fatalf("torch step = %v, want --index-url %q", torchArgs, tc.wantIndexURL)
				}
			} else if slices.Contains(torchArgs, "--index-url") {
				t.Fatalf("directml default step should not force --index-url: %v", torchArgs)
			}

			// Step 2: 安装 HF 生态包，必须携带 -c constraints 并尊重清华镜像
			hfArgs := cmds[2].Args
			if !hasFlagValue(hfArgs, "--index-url", TsinghuaPyPIIndexURL) {
				t.Fatalf("HF step should respect tsinghua mirror: %v", hfArgs)
			}
			if !hasFlagValue(hfArgs, "-c", wantConstraints) {
				t.Fatalf("HF step must pass -c %q: %v", wantConstraints, hfArgs)
			}
			for _, pkg := range []string{"transformers", "peft", "trl", "datasets", "accelerate", "pyyaml", "huggingface_hub", "safetensors", "tqdm"} {
				if !slices.Contains(hfArgs, pkg) {
					t.Fatalf("HF step missing %q: %v", pkg, hfArgs)
				}
			}
			if hasBNB := slices.Contains(hfArgs, "bitsandbytes"); hasBNB != tc.wantBNB {
				t.Fatalf("HF step bitsandbytes = %v, want %v: %v", hasBNB, tc.wantBNB, hfArgs)
			}
		})
	}

	t.Run("default mirror omits tsinghua on HF step", func(t *testing.T) {
		cmds, err := BuildTorchVenvCmds("uv.exe", venvDir, "cuda", "12.6", "default", "", "", nil)
		if err != nil {
			t.Fatalf("BuildTorchVenvCmds failed: %v", err)
		}
		if !hasFlagValue(cmds[1].Args, "--index-url", TorchIndexCUDA126) {
			t.Fatalf("expected cu126 index, got %v", cmds[1].Args)
		}
		if slices.Contains(cmds[2].Args, TsinghuaPyPIIndexURL) {
			t.Fatalf("HF step should not pass tsinghua when mirror=default: %v", cmds[2].Args)
		}
		if !hasFlagValue(cmds[2].Args, "-c", wantConstraints) {
			t.Fatalf("HF step must still pass -c %q: %v", wantConstraints, cmds[2].Args)
		}
	})

	t.Run("directml default mirror omits index-url", func(t *testing.T) {
		cmds, err := BuildTorchVenvCmds("uv.exe", venvDir, "directml", "", "default", "", "", nil)
		if err != nil {
			t.Fatalf("BuildTorchVenvCmds failed: %v", err)
		}
		if slices.Contains(cmds[1].Args, "--index-url") {
			t.Fatalf("directml step with mirror=default should not force --index-url: %v", cmds[1].Args)
		}
		if slices.Contains(cmds[2].Args, TsinghuaPyPIIndexURL) {
			t.Fatalf("HF step should not pass tsinghua when mirror=default: %v", cmds[2].Args)
		}
	})

	t.Run("directml explicit override wins over tsinghua mirror", func(t *testing.T) {
		override := "https://custom-mirror.example/simple"
		cmds, err := BuildTorchVenvCmds("uv.exe", venvDir, "directml", "", "tsinghua", "", override, nil)
		if err != nil {
			t.Fatalf("BuildTorchVenvCmds failed: %v", err)
		}
		if !hasFlagValue(cmds[1].Args, "--index-url", override) {
			t.Fatalf("expected override index %q on directml step, got %v", override, cmds[1].Args)
		}
		if slices.Contains(cmds[1].Args, TsinghuaPyPIIndexURL) {
			t.Fatalf("override should replace tsinghua on directml step: %v", cmds[1].Args)
		}
	})

	t.Run("invalid provider returns error", func(t *testing.T) {
		if _, err := BuildTorchVenvCmds("uv.exe", venvDir, "mlx", "", "tsinghua", "", "", nil); err == nil {
			t.Fatal("expected error for unsupported provider mlx")
		}
	})
}

func TestBuildTorchGGUFDepsCmds(t *testing.T) {
	venvDir := `C:\Users\demo\runtime\torch-venv`
	wantConstraints := `C:\Users\demo\runtime\torch-venv\torch_constraints.txt`

	cmds := BuildTorchGGUFDepsCmds("uv.exe", venvDir, "tsinghua", "https://py-mirror.example", nil)
	if len(cmds) != 1 {
		t.Fatalf("len(cmds) = %d, want 1", len(cmds))
	}
	args := cmds[0].Args
	if !hasFlagValue(args, "--index-url", TsinghuaPyPIIndexURL) {
		t.Fatalf("expected tsinghua index url: %v", args)
	}
	if !hasFlagValue(args, "-c", wantConstraints) {
		t.Fatalf("expected -c %q: %v", wantConstraints, args)
	}
	for _, pkg := range []string{"gguf==" + PinnedGGUFVersion, "sentencepiece", "protobuf", "numpy"} {
		if !slices.Contains(args, pkg) {
			t.Fatalf("missing pkg %q in %v", pkg, args)
		}
	}

	defaultCmds := BuildTorchGGUFDepsCmds("uv.exe", venvDir, "default", "", nil)
	if slices.Contains(defaultCmds[0].Args, TsinghuaPyPIIndexURL) {
		t.Fatalf("did not expect tsinghua mirror: %v", defaultCmds[0].Args)
	}
	if !hasFlagValue(defaultCmds[0].Args, "-c", wantConstraints) {
		t.Fatalf("expected constraints even for default mirror: %v", defaultCmds[0].Args)
	}
}

func TestWriteTorchConstraintsFile(t *testing.T) {
	constraintsPath := filepath.Join(t.TempDir(), "nested", "torch_constraints.txt")
	if err := WriteTorchConstraintsFile(constraintsPath, "2.5.1+cu124"); err != nil {
		t.Fatalf("WriteTorchConstraintsFile failed: %v", err)
	}
	got, err := os.ReadFile(constraintsPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "torch==2.5.1+cu124\n" {
		t.Fatalf("constraints content = %q, want %q", string(got), "torch==2.5.1+cu124\n")
	}

	if err := WriteTorchConstraintsFile(constraintsPath, "   "); err == nil {
		t.Fatal("expected error for empty torch version")
	}
	if err := WriteTorchConstraintsFile(constraintsPath, "2.5.1\nevil-pkg==1.0"); err == nil {
		t.Fatal("expected error for newline injection in torch version")
	}
}

func newWindowsTorchTestService(t *testing.T, freeDiskBytes uint64) (*Service, config.Paths, *config.Store, string) {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	fakeUV := writeFile(t, filepath.Join(t.TempDir(), "uv.exe"), 0o644)
	store := config.NewStore(paths)
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = fakeUV
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	svc := NewService(paths, store, tokens, task.NewManager(nil))
	svc.goos = "windows"
	svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
	svc.lookPathFn = func(string) (string, error) { return "", os.ErrNotExist }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "amd64",
			OSVersion:     "10.0.22631",
			TotalMemBytes: 32 * 1024 * 1024 * 1024,
			FreeDiskBytes: freeDiskBytes,
		}, nil
	}
	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{{
			Index:               0,
			Name:                "NVIDIA GeForce RTX 4060",
			Vendor:              "nvidia",
			IsDiscrete:          true,
			CUDAVersion:         "12.4",
			RecommendedProvider: "cuda",
		}}
	}
	return svc, paths, store, fakeUV
}

func TestEnsureTorchVenv_DiskPreflightBlocksInsufficientSpace(t *testing.T) {
	freeBytes := uint64(1.5 * 1024 * 1024 * 1024)
	svc, paths, _, _ := newWindowsTorchTestService(t, freeBytes)

	// 预先放置标记文件，确认空间不足时不会误删已有环境。
	sentinel := writeFile(t, filepath.Join(paths.TorchVenvDir, "keep.txt"), 0o644)

	runCalled := false
	svc.runProcessFn = func(context.Context, task.ProcessSpec, func(string, string)) error {
		runCalled = true
		return nil
	}

	err := svc.EnsureTorchVenv(context.Background(), "cuda", "tsinghua", false, nil)
	if err == nil {
		t.Fatal("expected disk preflight error for 1.5 GiB free with cuda (requires 6 GB)")
	}
	if runCalled {
		t.Fatal("runProcessFn must NOT be called when disk preflight fails")
	}
	if _, statErr := os.Stat(sentinel); statErr != nil {
		t.Fatalf("existing torch-venv must remain untouched on disk preflight failure: %v", statErr)
	}
}

func TestEnsureTorchVenv_WritesProviderState(t *testing.T) {
	svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)

	var recorded []task.ProcessSpec
	var constraintsDuringHF string
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			onLine("stdout", "2.5.1+cu124")
			return nil
		}
		if slices.Contains(spec.Args, "transformers") {
			data, err := os.ReadFile(filepath.Join(paths.TorchVenvDir, "torch_constraints.txt"))
			if err != nil {
				t.Errorf("torch_constraints.txt must exist before HF install step: %v", err)
			}
			constraintsDuringHF = string(data)
		}
		return nil
	}

	if err := svc.EnsureTorchVenv(context.Background(), "cuda", "tsinghua", false, nil); err != nil {
		t.Fatalf("EnsureTorchVenv failed: %v", err)
	}
	if len(recorded) != 4 {
		t.Fatalf("expected 4 steps (venv, torch, probe, hf), got %d: %+v", len(recorded), recorded)
	}
	if slices.Contains(recorded[1].Args, TsinghuaPyPIIndexURL) {
		t.Fatalf("torch step must not use TsinghuaPyPIIndexURL: %v", recorded[1].Args)
	}
	if !hasFlagValue(recorded[1].Args, "--index-url", TorchIndexCUDA124) {
		t.Fatalf("torch step should use cu124 index: %v", recorded[1].Args)
	}
	if constraintsDuringHF != "torch==2.5.1+cu124\n" {
		t.Fatalf("constraints content during HF step = %q, want %q", constraintsDuringHF, "torch==2.5.1+cu124\n")
	}
	if !hasFlagValue(recorded[3].Args, "-c", filepath.Join(paths.TorchVenvDir, "torch_constraints.txt")) {
		t.Fatalf("HF step missing -c constraints: %v", recorded[3].Args)
	}

	stateData, err := os.ReadFile(filepath.Join(paths.TorchVenvDir, "provider_state.json"))
	if err != nil {
		t.Fatalf("read provider_state.json: %v", err)
	}
	var st struct {
		Provider     string `json:"provider"`
		TorchVersion string `json:"torch_version"`
		InstalledAt  int64  `json:"installed_at"`
	}
	if err := json.Unmarshal(stateData, &st); err != nil {
		t.Fatalf("unmarshal provider_state.json: %v", err)
	}
	if st.Provider != "cuda" || st.TorchVersion != "2.5.1+cu124" || st.InstalledAt <= 0 {
		t.Fatalf("unexpected provider_state.json: %+v", st)
	}
}

func TestEnsureTorchVenv_RebuildsOnProviderSwitch(t *testing.T) {
	svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)

	// 模拟已安装的 cpu 环境及旧文件。
	staleFile := writeFile(t, filepath.Join(paths.TorchVenvDir, "stale_cpu_marker.txt"), 0o644)
	_ = writeFile(t, filepath.Join(paths.TorchVenvDir, "Scripts", "python.exe"), 0o644)
	if err := os.WriteFile(filepath.Join(paths.TorchVenvDir, "provider_state.json"), []byte(`{"provider":"cpu","torch_version":"2.5.1+cpu","installed_at":1735000000}`), 0o644); err != nil {
		t.Fatal(err)
	}

	var recorded []task.ProcessSpec
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			onLine("stdout", "2.4.1")
		}
		return nil
	}

	if err := svc.EnsureTorchVenv(context.Background(), "directml", "tsinghua", false, nil); err != nil {
		t.Fatalf("EnsureTorchVenv directml failed: %v", err)
	}
	if _, err := os.Stat(staleFile); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale cpu marker to be removed on provider switch, got err=%v", err)
	}
	if len(recorded) == 0 || len(recorded[0].Args) == 0 || recorded[0].Args[0] != "venv" {
		t.Fatalf("expected clean venv creation command first, got %+v", recorded)
	}
	if !hasFlagValue(recorded[1].Args, "--index-url", TsinghuaPyPIIndexURL) || !slices.Contains(recorded[1].Args, "torch-directml") {
		t.Fatalf("unexpected directml torch step: %v", recorded[1].Args)
	}

	st, ok := readProviderState(paths.TorchVenvDir)
	if !ok || st.Provider != "directml" || st.TorchVersion != "2.4.1" {
		t.Fatalf("unexpected rebuilt provider_state: ok=%v st=%+v", ok, st)
	}
}

func TestEnsureTorchVenv_SkipsVenvCreateWhenSameProviderExists(t *testing.T) {
	svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
	_ = writeFile(t, filepath.Join(paths.TorchVenvDir, "Scripts", "python.exe"), 0o644)
	if err := os.WriteFile(filepath.Join(paths.TorchVenvDir, "provider_state.json"), []byte(`{"provider":"cuda","torch_version":"2.5.1+cu124","installed_at":1735000000}`), 0o644); err != nil {
		t.Fatal(err)
	}

	var recorded []task.ProcessSpec
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			onLine("stdout", "2.6.0+cu124")
		}
		return nil
	}

	if err := svc.EnsureTorchVenv(context.Background(), "cuda", "tsinghua", true, nil); err != nil {
		t.Fatalf("EnsureTorchVenv upgrade failed: %v", err)
	}
	if len(recorded) != 3 {
		t.Fatalf("expected 3 steps (torch, probe, hf) without venv create, got %d: %+v", len(recorded), recorded)
	}
	if recorded[0].Args[0] == "venv" || !slices.Contains(recorded[0].Args, "--upgrade") {
		t.Fatalf("expected torch upgrade step without venv create, got %v", recorded[0].Args)
	}
	if !slices.Contains(recorded[2].Args, "--upgrade") {
		t.Fatalf("expected HF step to include --upgrade, got %v", recorded[2].Args)
	}
}

func TestEnsureTorchVenv_ProbeFailureStopsBeforeHFStep(t *testing.T) {
	svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)

	var recorded []task.ProcessSpec
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, _ func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			return errors.New("ImportError: DLL load failed while importing _C")
		}
		return nil
	}

	err := svc.EnsureTorchVenv(context.Background(), "cuda", "tsinghua", false, nil)
	if err == nil {
		t.Fatal("expected error when torch version probe fails")
	}
	for _, spec := range recorded {
		if slices.Contains(spec.Args, "transformers") {
			t.Fatalf("HF step must not run after probe failure: %v", spec.Args)
		}
	}
	if _, ok := readProviderState(paths.TorchVenvDir); ok {
		t.Fatal("provider_state.json must not be written when install fails")
	}
}

func TestEnsureRuntimeVenv_RoutesByOS(t *testing.T) {
	t.Run("windows routes to torch-venv", func(t *testing.T) {
		svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
			if isTorchVersionProbeArgs(spec.Args) {
				onLine("stdout", "2.5.1+cu124")
			}
			return nil
		}
		if err := svc.EnsureRuntimeVenv(context.Background(), "tsinghua", false, nil); err != nil {
			t.Fatalf("EnsureRuntimeVenv windows failed: %v", err)
		}
		st, ok := readProviderState(paths.TorchVenvDir)
		if !ok || st.Provider != "cuda" {
			t.Fatalf("expected torch provider_state cuda, got ok=%v st=%+v", ok, st)
		}
	})

	t.Run("darwin routes to mlx-venv", func(t *testing.T) {
		home := t.TempDir()
		paths := config.PathsForHome(home)
		if err := config.EnsureDirs(paths); err != nil {
			t.Fatal(err)
		}
		fakeUV := writeFile(t, filepath.Join(t.TempDir(), "uv"), 0o755)
		store := config.NewStore(paths)
		cfg := config.DefaultSettings(paths)
		cfg.CustomUVPath = fakeUV
		if err := store.Save(cfg); err != nil {
			t.Fatal(err)
		}
		svc := NewService(paths, store, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), task.NewManager(nil))
		svc.goos = "darwin"
		svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
		var recorded []task.ProcessSpec
		svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, _ func(string, string)) error {
			recorded = append(recorded, spec)
			return nil
		}
		if err := svc.EnsureRuntimeVenv(context.Background(), "tsinghua", false, nil); err != nil {
			t.Fatalf("EnsureRuntimeVenv darwin failed: %v", err)
		}
		if len(recorded) == 0 || !slices.Contains(recorded[1].Args, "mlx-lm[train]") {
			t.Fatalf("expected mlx-lm install command, got %+v", recorded)
		}
		if _, err := os.Stat(paths.TorchVenvDir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("darwin EnsureRuntimeVenv must not touch torch-venv: %v", err)
		}
	})
}

func TestEnsureGGUFVenv_WindowsReusesTorchVenv(t *testing.T) {
	t.Run("missing torch-venv returns CodeMissingDependency", func(t *testing.T) {
		svc, _, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		err := svc.EnsureGGUFVenv(context.Background(), "tsinghua", "", nil)
		if err == nil {
			t.Fatal("expected error when torch-venv is missing")
		}
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) || appErr.Code != errorsx.CodeMissingDependency {
			t.Fatalf("expected CodeMissingDependency, got %T: %v", err, err)
		}
	})

	t.Run("reuses torch-venv with constraints and downloads script", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("#!/usr/bin/env python3\nimport gguf\n"))
		}))
		defer srv.Close()

		svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.convertScriptURL = srv.URL
		_ = writeFile(t, filepath.Join(paths.TorchVenvDir, "Scripts", "python.exe"), 0o644)

		var recorded []task.ProcessSpec
		svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
			recorded = append(recorded, spec)
			if isTorchVersionProbeArgs(spec.Args) {
				onLine("stdout", "2.5.1+cu124")
			}
			return nil
		}

		if err := svc.EnsureGGUFVenv(context.Background(), "tsinghua", "", nil); err != nil {
			t.Fatalf("EnsureGGUFVenv windows failed: %v", err)
		}
		if len(recorded) != 2 {
			t.Fatalf("expected probe + pip install commands, got %d: %+v", len(recorded), recorded)
		}
		installArgs := recorded[1].Args
		if !hasFlagValue(installArgs, "-c", filepath.Join(paths.TorchVenvDir, "torch_constraints.txt")) {
			t.Fatalf("expected constraints guard on GGUF deps install: %v", installArgs)
		}
		if !slices.Contains(installArgs, "gguf=="+PinnedGGUFVersion) {
			t.Fatalf("expected pinned gguf version: %v", installArgs)
		}
		if _, err := os.Stat(paths.GGUFVenvDir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("windows EnsureGGUFVenv must not create standalone gguf-venv: %v", err)
		}
		scriptPath := filepath.Join(paths.GGUFToolsDir, "convert_hf_to_gguf.py")
		if _, err := os.Stat(scriptPath); err != nil {
			t.Fatalf("expected downloaded convert_hf_to_gguf.py at %q: %v", scriptPath, err)
		}
	})
}

func TestDownloadConvertHFToGGUF(t *testing.T) {
	t.Run("atomic download succeeds and validates sha", func(t *testing.T) {
		body := "#!/usr/bin/env python3\nimport sys\nimport gguf\nprint('ok')\n"
		sum := sha256.Sum256([]byte(body))
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(body))
		}))
		defer srv.Close()

		svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.convertScriptURL = srv.URL
		svc.convertScriptSHA256 = hex.EncodeToString(sum[:])

		gotPath, err := svc.DownloadConvertHFToGGUF(context.Background(), nil)
		if err != nil {
			t.Fatalf("DownloadConvertHFToGGUF failed: %v", err)
		}
		wantPath := filepath.Join(paths.GGUFToolsDir, "convert_hf_to_gguf.py")
		if gotPath != wantPath {
			t.Fatalf("gotPath = %q, want %q", gotPath, wantPath)
		}
		data, err := os.ReadFile(wantPath)
		if err != nil {
			t.Fatal(err)
		}
		if string(data) != body {
			t.Fatalf("downloaded body mismatch: %q", string(data))
		}
	})

	t.Run("warns when script references gguf-py", func(t *testing.T) {
		body := "#!/usr/bin/env python3\nimport sys\nsys.path.insert(1, 'gguf-py')\nimport gguf\n"
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(body))
		}))
		defer srv.Close()

		svc, _, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.convertScriptURL = srv.URL
		var logs []string
		if _, err := svc.DownloadConvertHFToGGUF(context.Background(), func(line string) {
			logs = append(logs, line)
		}); err != nil {
			t.Fatalf("DownloadConvertHFToGGUF failed: %v", err)
		}
		joined := strings.Join(logs, "\n")
		if !strings.Contains(joined, "gguf-py") {
			t.Fatalf("expected warning log mentioning gguf-py, got %q", joined)
		}
	})

	t.Run("http 500 leaves no partial file", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte("server error"))
		}))
		defer srv.Close()

		svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.convertScriptURL = srv.URL
		if _, err := svc.DownloadConvertHFToGGUF(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "HTTP 500") {
			t.Fatalf("expected HTTP 500 error, got %v", err)
		}
		target := filepath.Join(paths.GGUFToolsDir, "convert_hf_to_gguf.py")
		if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected no target file on HTTP 500, got err=%v", err)
		}
		assertNoTempFiles(t, paths.GGUFToolsDir)
	})

	t.Run("empty body and sha mismatch leave no partial file", func(t *testing.T) {
		emptySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("   \n"))
		}))
		defer emptySrv.Close()

		svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		svc.convertScriptURL = emptySrv.URL
		if _, err := svc.DownloadConvertHFToGGUF(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "内容为空") {
			t.Fatalf("expected empty body error, got %v", err)
		}
		assertNoTempFiles(t, paths.GGUFToolsDir)

		badSHASrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("#!/usr/bin/env python3\nprint('x')\n"))
		}))
		defer badSHASrv.Close()
		svc.convertScriptURL = badSHASrv.URL
		svc.convertScriptSHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
		if _, err := svc.DownloadConvertHFToGGUF(context.Background(), nil); err == nil || !strings.Contains(err.Error(), "SHA-256") {
			t.Fatalf("expected SHA-256 mismatch error, got %v", err)
		}
		assertNoTempFiles(t, paths.GGUFToolsDir)
	})

	t.Run("network error returns actionable CN guidance", func(t *testing.T) {
		svc, _, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hj, ok := w.(http.Hijacker)
			if !ok {
				http.Error(w, "no hijack", http.StatusInternalServerError)
				return
			}
			conn, _, err := hj.Hijack()
			if err == nil {
				_ = conn.Close()
			}
		}))
		svc.convertScriptURL = srv.URL
		defer srv.Close()

		_, err := svc.DownloadConvertHFToGGUF(context.Background(), nil)
		if err == nil {
			t.Fatal("expected network error")
		}
		if !strings.Contains(err.Error(), "custom_llama_cpp_dir") {
			// Connection EOF / reset triggers CodeNetworkTimeout guidance.
			var appErr errorsx.AppError
			if !errors.As(err, &appErr) {
				t.Fatalf("expected CN guidance mentioning custom_llama_cpp_dir, got %v", err)
			}
			t.Fatalf("expected custom_llama_cpp_dir in AppError %+v", appErr)
		}
	})
}

func TestEnsureGGUFVenv_ZeroByteConstraintsRegeneratedAndLogsToTask(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("#!/usr/bin/env python3\nimport gguf\n"))
	}))
	defer srv.Close()

	svc, paths, _, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
	svc.convertScriptURL = srv.URL
	_ = writeFile(t, filepath.Join(paths.TorchVenvDir, "Scripts", "python.exe"), 0o644)
	constraintsPath := filepath.Join(paths.TorchVenvDir, "torch_constraints.txt")
	if err := os.WriteFile(constraintsPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}

	var recorded []task.ProcessSpec
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			onLine("stdout", "2.5.1+cu124")
		}
		return nil
	}

	if err := svc.EnsureGGUFVenv(context.Background(), "tsinghua", "", nil); err != nil {
		t.Fatalf("EnsureGGUFVenv failed: %v", err)
	}
	if len(recorded) != 2 {
		t.Fatalf("expected probe + install commands when constraints file is 0 bytes, got %d: %+v", len(recorded), recorded)
	}
	data, err := os.ReadFile(constraintsPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(data)) != "torch==2.5.1+cu124" {
		t.Fatalf("expected regenerated torch_constraints.txt, got %q", string(data))
	}

	ids := svc.tasks.RecentTaskIDs(5)
	if len(ids) == 0 {
		t.Fatal("expected active task record")
	}
	var joined strings.Builder
	for _, entry := range svc.tasks.Logs(ids[len(ids)-1]) {
		joined.WriteString(entry.Line)
		joined.WriteByte('\n')
	}
	if !strings.Contains(joined.String(), "convert_hf_to_gguf.py") {
		t.Fatalf("expected download log lines in task logs, got %q", joined.String())
	}
}

func TestRemoveTorchVenvDir_RejectsRoots(t *testing.T) {
	for _, bad := range []string{"", ".", "/", `\`, `C:\`, `D:/`, "C:"} {
		if err := removeTorchVenvDir(bad); err == nil {
			t.Errorf("removeTorchVenvDir(%q) = nil, want error", bad)
		}
	}
}

func TestEnsureTorchVenv_ExplicitProviderOverridesPreferred(t *testing.T) {
	svc, paths, store, _ := newWindowsTorchTestService(t, 50*1024*1024*1024)
	cfg, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	cfg.PreferredProvider = "cuda"
	cfg.PreferredGPUIndex = -1
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{
			{Index: 0, Name: "NVIDIA RTX 4060", Vendor: "nvidia", VRAMGB: 8, IsDiscrete: true, CUDAVersion: "12.6", RecommendedProvider: "cuda"},
			{Index: 1, Name: "AMD Radeon RX 6750 GRE 12GB", Vendor: "amd", VRAMGB: 12, IsDiscrete: true, ArchTag: "gfx1031", RecommendedProvider: "directml"},
		}
	}
	var recorded []task.ProcessSpec
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		recorded = append(recorded, spec)
		if isTorchVersionProbeArgs(spec.Args) {
			onLine("stdout", "2.4.1")
		}
		return nil
	}

	if err := svc.EnsureTorchVenv(context.Background(), "directml", "tsinghua", false, nil); err != nil {
		t.Fatalf("EnsureTorchVenv(directml) failed: %v", err)
	}
	if len(recorded) < 2 || !slices.Contains(recorded[1].Args, "torch-directml") {
		t.Fatalf("expected torch-directml install step when overriding provider=directml, got %+v", recorded)
	}
	st, ok := readProviderState(paths.TorchVenvDir)
	if !ok || st.Provider != "directml" {
		t.Fatalf("expected provider_state directml, got ok=%v st=%+v", ok, st)
	}
}

func TestTorchVersionProbeScript_UsesDistMetadataAndImportsTorch(t *testing.T) {
	if !isTorchVersionProbeArgs([]string{"-c", torchVersionProbeScript}) {
		t.Fatalf("torchVersionProbeScript = %q, want import torch and importlib.metadata.version('torch')", torchVersionProbeScript)
	}
	if strings.Contains(torchVersionProbeScript, "torch.__version__") {
		t.Fatalf("torchVersionProbeScript must not use torch.__version__ (may contain +cpu absent from PyPI metadata): %q", torchVersionProbeScript)
	}
}

func isTorchVersionProbeArgs(args []string) bool {
	if len(args) < 2 || args[0] != "-c" {
		return false
	}
	script := args[1]
	return strings.Contains(script, "importlib.metadata.version('torch')") &&
		(strings.Contains(script, ", torch;") || strings.Contains(script, "import torch"))
}

func hasFlagValue(args []string, flag, want string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == want {
			return true
		}
	}
	return false
}

func envHas(env []string, key, want string) bool {
	prefix := key + "="
	for _, entry := range env {
		if strings.HasPrefix(entry, prefix) {
			return strings.TrimPrefix(entry, prefix) == want
		}
	}
	return false
}

func assertNoTempFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return
		}
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Fatalf("found leftover temp file %q in %q", e.Name(), dir)
		}
	}
}
