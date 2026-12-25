package env

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

func TestIsExecutableFileForOS(t *testing.T) {
	dir := t.TempDir()
	exePath := writeFile(t, filepath.Join(dir, "foo.exe"), 0o644)
	upperExe := writeFile(t, filepath.Join(dir, "BAR.EXE"), 0o644)
	cmdPath := writeFile(t, filepath.Join(dir, "run.cmd"), 0o644)
	batPath := writeFile(t, filepath.Join(dir, "run.BAT"), 0o644)
	comPath := writeFile(t, filepath.Join(dir, "tool.com"), 0o644)
	pyPath := writeFile(t, filepath.Join(dir, "script.py"), 0o755)
	dirExe := filepath.Join(dir, "folder.exe")
	if err := os.Mkdir(dirExe, 0o755); err != nil {
		t.Fatal(err)
	}

	// Windows: 仅校验普通文件与可执行扩展名（忽略 POSIX +x 位）。
	for _, p := range []string{exePath, upperExe, cmdPath, batPath, comPath} {
		if !IsExecutableFileForOS("windows", p) {
			t.Errorf("IsExecutableFileForOS(windows, %q) = false, want true", p)
		}
	}
	for _, p := range []string{pyPath, dirExe, "", filepath.Join(dir, "missing.exe")} {
		if IsExecutableFileForOS("windows", p) {
			t.Errorf("IsExecutableFileForOS(windows, %q) = true, want false", p)
		}
	}

	// Darwin: 仅校验普通文件与 POSIX +x 位。
	if IsExecutableFileForOS("darwin", exePath) {
		t.Errorf("IsExecutableFileForOS(darwin, %q) = true, want false (mode 0644)", exePath)
	}
	if !IsExecutableFileForOS("darwin", pyPath) {
		t.Errorf("IsExecutableFileForOS(darwin, %q) = false, want true (mode 0755)", pyPath)
	}
}

func TestResolveBundledUVForOS(t *testing.T) {
	t.Run("darwin bundle path", func(t *testing.T) {
		tmp := t.TempDir()
		exePath := writeFile(t, filepath.Join(tmp, "App.app", "Contents", "MacOS", "App"), 0o755)
		uvPath := writeFile(t, filepath.Join(tmp, "App.app", "Contents", "Resources", "bin", "uv"), 0o755)
		if got := ResolveBundledUVForOS("darwin", exePath); got != uvPath {
			t.Fatalf("ResolveBundledUVForOS(darwin) = %q, want %q", got, uvPath)
		}
	})

	t.Run("windows resources bin beats root uv.exe", func(t *testing.T) {
		tmp := t.TempDir()
		exePath := writeFile(t, filepath.Join(tmp, "MLXWorkbench.exe"), 0o644)
		rootUV := writeFile(t, filepath.Join(tmp, "uv.exe"), 0o644)

		if got := ResolveBundledUVForOS("windows", exePath); got != rootUV {
			t.Fatalf("expected fallback root uv.exe %q, got %q", rootUV, got)
		}

		resUV := writeFile(t, filepath.Join(tmp, "resources", "bin", "uv.exe"), 0o644)
		if got := ResolveBundledUVForOS("windows", exePath); got != resUV {
			t.Fatalf("expected resources/bin/uv.exe %q, got %q", resUV, got)
		}
	})
}

func TestVenvPythonPathForOS(t *testing.T) {
	if got := VenvPythonPathForOS("darwin", "/opt/runtime/mlx-venv"); got != filepath.Join("/opt/runtime/mlx-venv", "bin", "python") {
		t.Fatalf("darwin path = %q", got)
	}
	if got := VenvPythonPathForOS("windows", `C:\Users\demo\runtime\torch-venv`); got != `C:\Users\demo\runtime\torch-venv\Scripts\python.exe` {
		t.Fatalf("windows path = %q, want %q", got, `C:\Users\demo\runtime\torch-venv\Scripts\python.exe`)
	}
}

func TestFindLlamaCPPForOSWindows(t *testing.T) {
	t.Run("priority customDir > ggufToolsDir > PATH > prefixes", func(t *testing.T) {
		customDir := t.TempDir()
		ggufToolsDir := t.TempDir()
		pathDir1 := t.TempDir()
		pathDir2 := t.TempDir()
		wingetLinks := t.TempDir()
		programFiles := t.TempDir()
		localAppData := t.TempDir()

		// 全部层都放置部分或全部文件，验证逐字段优先级。
		customQuant := writeFile(t, filepath.Join(customDir, "llama-quantize.exe"), 0o644)
		_ = writeFile(t, filepath.Join(ggufToolsDir, "llama-quantize.exe"), 0o644)
		toolsConv := writeFile(t, filepath.Join(ggufToolsDir, "convert_hf_to_gguf.py"), 0o644)
		_ = writeFile(t, filepath.Join(pathDir1, "convert_hf_to_gguf.py"), 0o644)
		pathServer := writeFile(t, filepath.Join(pathDir2, "llama-server.exe"), 0o644)
		_ = writeFile(t, filepath.Join(wingetLinks, "llama-server.exe"), 0o644)
		_ = writeFile(t, filepath.Join(programFiles, "bin", "llama-quantize.exe"), 0o644)
		_ = writeFile(t, filepath.Join(localAppData, "llama-server.exe"), 0o644)

		got := FindLlamaCPPForOS("windows", customDir, ggufToolsDir, pathDir1+";"+pathDir2, []string{wingetLinks, programFiles, localAppData})
		if got.QuantizePath != customQuant {
			t.Fatalf("QuantizePath = %q, want %q", got.QuantizePath, customQuant)
		}
		if got.ConvertScriptPath != toolsConv {
			t.Fatalf("ConvertScriptPath = %q, want %q", got.ConvertScriptPath, toolsConv)
		}
		if got.ServerPath != pathServer {
			t.Fatalf("ServerPath = %q, want %q", got.ServerPath, pathServer)
		}
	})

	t.Run("falls back to winget packages and program files prefixes", func(t *testing.T) {
		wingetPackages := filepath.Join(t.TempDir(), "Packages")
		progFiles := t.TempDir()
		localApp := t.TempDir()

		pkgServer := writeFile(t, filepath.Join(wingetPackages, "ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe", "llama-server.exe"), 0o644)
		pfQuant := writeFile(t, filepath.Join(progFiles, "bin", "llama-quantize.exe"), 0o644)
		laConv := writeFile(t, filepath.Join(localApp, "convert_hf_to_gguf.py"), 0o644)

		got := FindLlamaCPPForOS("windows", "", "", "", []string{wingetPackages, progFiles, localApp})
		if got.QuantizePath != pfQuant || got.ServerPath != pkgServer || got.ConvertScriptPath != laConv {
			t.Fatalf("got %+v, want quant=%q server=%q conv=%q", got, pfQuant, pkgServer, laConv)
		}
	})
}

func TestDetectWindowsProviderMismatch(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)

	// 写入已安装的 cpu provider_state.json。
	writeFile(t, filepath.Join(paths.TorchVenvDir, "provider_state.json"), 0o644)
	if err := os.WriteFile(filepath.Join(paths.TorchVenvDir, "provider_state.json"), []byte(`{"provider":"cpu","torch_version":"2.5.1+cpu","installed_at":1735000000}`), 0o644); err != nil {
		t.Fatal(err)
	}

	const gib = uint64(1024 * 1024 * 1024)
	svc := NewService(paths, store, tokens, task.NewManager(nil))
	svc.goos = "windows"
	svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
	svc.lookPathFn = func(string) (string, error) { return "", os.ErrNotExist }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "amd64",
			ChipName:      "AMD Ryzen 7 7800X3D",
			OSVersion:     "10.0.19045",
			TotalMemBytes: 32 * gib,
			FreeDiskBytes: 120 * gib,
		}, nil
	}
	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{
			{
				Index:               0,
				Name:                "AMD Radeon RX 6750 GRE 12GB",
				Vendor:              "amd",
				VRAMBytes:           12 * gib,
				VRAMGB:              12,
				IsDiscrete:          true,
				ArchTag:             "gfx1031",
				RecommendedProvider: "directml",
			},
		}
	}
	svc.probeTorchVenvFn = func(context.Context) (runtimeProbePayload, bool, error) {
		return runtimeProbePayload{
			PythonVersion: "3.12.8",
			Arch:          "AMD64",
			TorchVersion:  "2.5.1+cpu",
		}, true, nil
	}

	st, err := svc.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect failed: %v", err)
	}
	if !st.ArchSupported {
		t.Fatalf("expected ArchSupported=true on windows/amd64, got %+v", st)
	}
	if st.Platform != "windows" || st.Backend != "torch" {
		t.Fatalf("unexpected platform/backend: platform=%q backend=%q", st.Platform, st.Backend)
	}
	if st.Provider != "directml" {
		t.Fatalf("Provider = %q, want directml", st.Provider)
	}
	if st.InstalledProvider != "cpu" {
		t.Fatalf("InstalledProvider = %q, want cpu", st.InstalledProvider)
	}
	if !st.ProviderMismatch {
		t.Fatalf("expected ProviderMismatch=true, got %+v", st)
	}
	if st.RuntimeVenvReady {
		t.Fatalf("expected RuntimeVenvReady=false on provider mismatch, got %+v", st)
	}
	if st.SelectedGPU == nil || st.VRAMGB != 12 || st.OSVersion != "10.0.19045" {
		t.Fatalf("unexpected GPU/OS metadata: %+v", st)
	}
	joinedWarnings := strings.Join(st.Capabilities.Warnings, "\n")
	if !strings.Contains(joinedWarnings, "cpu") || !strings.Contains(joinedWarnings, "directml") {
		t.Fatalf("expected mismatch warning mentioning cpu and directml, got %v", st.Capabilities.Warnings)
	}
	if svc.Backend() != "torch" {
		t.Fatalf("Backend() = %q, want torch", svc.Backend())
	}
	if svc.RuntimePythonPath() != svc.TorchPythonPath() {
		t.Fatalf("RuntimePythonPath() = %q, want TorchPythonPath() = %q", svc.RuntimePythonPath(), svc.TorchPythonPath())
	}
}

func TestDetectWindowsDirectMLReady(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)

	writeFile(t, filepath.Join(paths.TorchVenvDir, "provider_state.json"), 0o644)
	if err := os.WriteFile(filepath.Join(paths.TorchVenvDir, "provider_state.json"), []byte(`{"provider":"directml","torch_version":"2.4.1","installed_at":"2026-12-25T00:00:00Z"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	const gib = uint64(1024 * 1024 * 1024)
	svc := NewService(paths, store, tokens, task.NewManager(nil))
	svc.goos = "windows"
	svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
	svc.lookPathFn = func(string) (string, error) { return "", os.ErrNotExist }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "amd64",
			ChipName:      "AMD Ryzen 7 7800X3D",
			OSVersion:     "10.0.22631",
			TotalMemBytes: 32 * gib,
			FreeDiskBytes: 120 * gib,
		}, nil
	}
	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{
			{
				Index:               0,
				Name:                "AMD Radeon RX 6750 GRE 12GB",
				Vendor:              "amd",
				VRAMBytes:           12 * gib,
				VRAMGB:              12,
				IsDiscrete:          true,
				ArchTag:             "gfx1031",
				RecommendedProvider: "directml",
			},
		}
	}
	svc.probeTorchVenvFn = func(context.Context) (runtimeProbePayload, bool, error) {
		return runtimeProbePayload{
			PythonVersion: "3.12.8",
			Arch:          "AMD64",
			TorchVersion:  "2.4.1",
			DMLAvailable:  true,
			GGUFVersion:   "0.14.0",
		}, true, nil
	}

	st, err := svc.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect failed: %v", err)
	}
	if !st.RuntimeVenvReady || st.ProviderMismatch {
		t.Fatalf("expected RuntimeVenvReady=true and ProviderMismatch=false, got %+v", st)
	}
	if st.InstalledProvider != "directml" || st.TorchVersion != "2.4.1" {
		t.Fatalf("unexpected installed provider/torch version: %+v", st)
	}
	if !st.GGUFVenvReady {
		t.Fatalf("expected GGUFVenvReady=true when gguf_version present in torch-venv")
	}

	// dml_available=false 时即使 provider_state.json 匹配也应标记未就绪。
	svc.probeTorchVenvFn = func(context.Context) (runtimeProbePayload, bool, error) {
		return runtimeProbePayload{
			PythonVersion: "3.12.8",
			Arch:          "AMD64",
			TorchVersion:  "2.4.1",
			DMLAvailable:  false,
		}, true, nil
	}
	st, err = svc.Detect(context.Background())
	if err != nil {
		t.Fatalf("second Detect failed: %v", err)
	}
	if st.RuntimeVenvReady || st.GGUFVenvReady {
		t.Fatalf("expected RuntimeVenvReady=false and GGUFVenvReady=false, got %+v", st)
	}
}

func TestDetectWindowsROCmReadiness(t *testing.T) {
	cases := []struct {
		name          string
		cudaAvailable bool
		rocmVersion   string
		wantReady     bool
	}{
		{name: "rocm_version_without_cuda_available", cudaAvailable: false, rocmVersion: "7.2.1", wantReady: false},
		{name: "cuda_available_without_rocm_version", cudaAvailable: true, rocmVersion: "", wantReady: false},
		{name: "both_cuda_available_and_rocm_version", cudaAvailable: true, rocmVersion: "7.2.1", wantReady: true},
	}

	const gib = uint64(1024 * 1024 * 1024)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			paths := config.PathsForHome(home)
			if err := config.EnsureDirs(paths); err != nil {
				t.Fatal(err)
			}
			store := config.NewStore(paths)
			tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)

			statePath := filepath.Join(paths.TorchVenvDir, "provider_state.json")
			writeFile(t, statePath, 0o644)
			if err := os.WriteFile(statePath, []byte(`{"provider":"rocm","torch_version":"2.6.0+rocm7.2.1"}`), 0o644); err != nil {
				t.Fatal(err)
			}

			svc := NewService(paths, store, tokens, task.NewManager(nil))
			svc.goos = "windows"
			svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
			svc.lookPathFn = func(string) (string, error) { return "", os.ErrNotExist }
			svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
				return sysmon.Snapshot{
					Arch:          "amd64",
					OSVersion:     "10.0.22631",
					TotalMemBytes: 32 * gib,
					FreeDiskBytes: 120 * gib,
				}, nil
			}
			svc.detectGPUsFn = func(context.Context) []GPUInfo {
				return []GPUInfo{
					{
						Index:               0,
						Name:                "AMD Radeon RX 7900 XTX",
						Vendor:              "amd",
						VRAMBytes:           24 * gib,
						VRAMGB:              24,
						IsDiscrete:          true,
						ArchTag:             "gfx1100",
						RecommendedProvider: "rocm",
					},
				}
			}
			svc.probeTorchVenvFn = func(context.Context) (runtimeProbePayload, bool, error) {
				return runtimeProbePayload{
					PythonVersion: "3.12.8",
					Arch:          "AMD64",
					TorchVersion:  "2.6.0+rocm7.2.1",
					CUDAAvailable: tc.cudaAvailable,
					ROCmVersion:   tc.rocmVersion,
				}, true, nil
			}

			st, err := svc.Detect(context.Background())
			if err != nil {
				t.Fatalf("Detect failed: %v", err)
			}
			if st.Provider != "rocm" || st.ProviderMismatch {
				t.Fatalf("unexpected provider status: provider=%q mismatch=%v", st.Provider, st.ProviderMismatch)
			}
			if st.RuntimeVenvReady != tc.wantReady {
				t.Fatalf("RuntimeVenvReady = %v, want %v (cuda=%v rocm=%q)", st.RuntimeVenvReady, tc.wantReady, tc.cudaAvailable, tc.rocmVersion)
			}
		})
	}
}

func TestCachedStatus_ReturnsDeepCopy(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	svc := NewService(paths, store, tokens, task.NewManager(nil))

	if _, ok := svc.CachedStatus(); ok {
		t.Fatal("expected CachedStatus ok=false before Detect")
	}

	svc.goos = "windows"
	svc.exePathFn = func() (string, error) { return "", os.ErrNotExist }
	svc.lookPathFn = func(string) (string, error) { return "", os.ErrNotExist }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{Arch: "amd64", OSVersion: "10.0.22631", TotalMemBytes: 16 * 1024 * 1024 * 1024, FreeDiskBytes: 64 * 1024 * 1024 * 1024}, nil
	}
	svc.detectGPUsFn = func(context.Context) []GPUInfo {
		return []GPUInfo{{Index: 0, Name: "RTX 4060", Vendor: "nvidia", VRAMGB: 8, RecommendedProvider: "cuda"}}
	}
	svc.probeTorchVenvFn = func(context.Context) (runtimeProbePayload, bool, error) {
		return runtimeProbePayload{TorchVersion: "2.5.1+cu124", CUDAAvailable: true}, true, nil
	}

	if _, err := svc.Detect(context.Background()); err != nil {
		t.Fatalf("Detect failed: %v", err)
	}

	snap1, ok := svc.CachedStatus()
	if !ok {
		t.Fatal("expected CachedStatus ok=true after Detect")
	}
	snap1.GPUCandidates[0].Name = "MUTATED"
	snap1.SelectedGPU.Name = "MUTATED"
	if len(snap1.Capabilities.Warnings) > 0 {
		snap1.Capabilities.Warnings[0] = "MUTATED"
	} else {
		snap1.Capabilities.Warnings = append(snap1.Capabilities.Warnings, "MUTATED")
	}

	snap2, ok := svc.CachedStatus()
	if !ok {
		t.Fatal("expected CachedStatus ok=true on second call")
	}
	if snap2.GPUCandidates[0].Name != "RTX 4060" {
		t.Fatalf("GPUCandidates mutated through CachedStatus: %+v", snap2.GPUCandidates)
	}
	if snap2.SelectedGPU == nil || snap2.SelectedGPU.Name != "RTX 4060" {
		t.Fatalf("SelectedGPU mutated through CachedStatus: %+v", snap2.SelectedGPU)
	}
	for _, w := range snap2.Capabilities.Warnings {
		if w == "MUTATED" {
			t.Fatalf("Capabilities.Warnings mutated through CachedStatus: %v", snap2.Capabilities.Warnings)
		}
	}
}
