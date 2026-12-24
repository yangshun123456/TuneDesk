package env

import (
	"context"
	"errors"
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

func TestClassifyMemoryTier(t *testing.T) {
	cases := []struct {
		gb   float64
		want string
	}{
		{8, "8gb"},
		{10, "8gb"},
		{10.01, "16gb"},
		{12, "16gb"},
		{16, "16gb"},
		{18, "16gb"},
		{20, "16gb"},
		{20.01, "24gb"},
		{24, "24gb"},
		{28, "24gb"},
		{28.01, "32gb+"},
		{32, "32gb+"},
		{36, "32gb+"},
		{64, "32gb+"},
		{128, "32gb+"},
	}

	for _, tc := range cases {
		if got := ClassifyMemoryTier(tc.gb); got != tc.want {
			t.Errorf("ClassifyMemoryTier(%.2f) = %q, want %q", tc.gb, got, tc.want)
		}
	}
}

func TestResolveBundledUV(t *testing.T) {
	tmp := t.TempDir()
	appDir := filepath.Join(tmp, "MLXWorkbench.app", "Contents")
	exePath := filepath.Join(appDir, "MacOS", "MLXWorkbench")
	uvPath := filepath.Join(appDir, "Resources", "bin", "uv")

	if err := os.MkdirAll(filepath.Dir(exePath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exePath, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	// Missing bundled uv.
	if got := ResolveBundledUV(exePath); got != "" {
		t.Fatalf("expected empty when missing, got %q", got)
	}
	if got := ResolveBundledUV(""); got != "" {
		t.Fatalf("expected empty for empty exePath, got %q", got)
	}

	// Non-executable uv should be ignored.
	if err := os.MkdirAll(filepath.Dir(uvPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(uvPath, []byte("#!/bin/sh\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := ResolveBundledUV(exePath); got != "" {
		t.Fatalf("expected empty for non-executable uv, got %q", got)
	}

	// Directory named uv should be ignored.
	if err := os.Remove(uvPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(uvPath, 0o755); err != nil {
		t.Fatal(err)
	}
	if got := ResolveBundledUV(exePath); got != "" {
		t.Fatalf("expected empty for directory uv, got %q", got)
	}

	// Executable regular file should match.
	if err := os.Remove(uvPath); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(uvPath, []byte("#!/bin/sh\necho uv\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := ResolveBundledUV(exePath); got != uvPath {
		t.Fatalf("ResolveBundledUV(%q) = %q, want %q", exePath, got, uvPath)
	}
}

func TestFindLlamaCPP(t *testing.T) {
	t.Run("homebrew opt libexec layout", func(t *testing.T) {
		brew := t.TempDir()
		quant := writeFile(t, filepath.Join(brew, "opt", "llama.cpp", "bin", "llama-quantize"), 0o755)
		conv := writeFile(t, filepath.Join(brew, "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"), 0o644)

		gotQuant, gotConv := FindLlamaCPP("", "", []string{brew})
		if gotQuant != quant || gotConv != conv {
			t.Fatalf("got (%q, %q), want (%q, %q)", gotQuant, gotConv, quant, conv)
		}
	})

	t.Run("homebrew flat bin and libexec layout", func(t *testing.T) {
		brew := t.TempDir()
		quant := writeFile(t, filepath.Join(brew, "bin", "llama-quantize"), 0o755)
		conv := writeFile(t, filepath.Join(brew, "libexec", "convert_hf_to_gguf.py"), 0o644)

		gotQuant, gotConv := FindLlamaCPP("", "", []string{brew})
		if gotQuant != quant || gotConv != conv {
			t.Fatalf("got (%q, %q), want (%q, %q)", gotQuant, gotConv, quant, conv)
		}
	})

	t.Run("custom dir overrides path and brew", func(t *testing.T) {
		custom := t.TempDir()
		pathDir := t.TempDir()
		brew := t.TempDir()

		customQuant := writeFile(t, filepath.Join(custom, "bin", "llama-quantize"), 0o755)
		customConv := writeFile(t, filepath.Join(custom, "convert_hf_to_gguf.py"), 0o644)
		_ = writeFile(t, filepath.Join(pathDir, "llama-quantize"), 0o755)
		_ = writeFile(t, filepath.Join(pathDir, "convert_hf_to_gguf.py"), 0o644)
		_ = writeFile(t, filepath.Join(brew, "opt", "llama.cpp", "bin", "llama-quantize"), 0o755)
		_ = writeFile(t, filepath.Join(brew, "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"), 0o644)

		gotQuant, gotConv := FindLlamaCPP(custom, pathDir, []string{brew})
		if gotQuant != customQuant || gotConv != customConv {
			t.Fatalf("got (%q, %q), want (%q, %q)", gotQuant, gotConv, customQuant, customConv)
		}
	})

	t.Run("path finds quantize and relative libexec convert script", func(t *testing.T) {
		prefix := t.TempDir()
		binDir := filepath.Join(prefix, "bin")
		quant := writeFile(t, filepath.Join(binDir, "llama-quantize"), 0o755)
		conv := writeFile(t, filepath.Join(prefix, "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"), 0o644)

		gotQuant, gotConv := FindLlamaCPP("", binDir, []string{t.TempDir()})
		if gotQuant != quant || gotConv != conv {
			t.Fatalf("got (%q, %q), want (%q, %q)", gotQuant, gotConv, quant, conv)
		}
	})

	t.Run("non-executable llama-quantize is ignored", func(t *testing.T) {
		custom := t.TempDir()
		_ = writeFile(t, filepath.Join(custom, "llama-quantize"), 0o644)
		gotQuant, gotConv := FindLlamaCPP(custom, "", []string{t.TempDir()})
		if gotQuant != "" || gotConv != "" {
			t.Fatalf("expected empty, got (%q, %q)", gotQuant, gotConv)
		}
	})
}

func TestBuildMLXVenvCmds(t *testing.T) {
	cmds := BuildMLXVenvCmds("/app/uv", "/data/runtime/mlx-venv", "tsinghua", "https://mirror.example/python", false, []string{"PATH=/usr/bin"})
	if len(cmds) != 2 {
		t.Fatalf("expected 2 commands, got %d", len(cmds))
	}

	if cmds[0].Cmd != "/app/uv" {
		t.Fatalf("cmd[0].Cmd = %q, want /app/uv", cmds[0].Cmd)
	}
	wantVenvArgs := []string{"venv", "--python", "3.12", "/data/runtime/mlx-venv"}
	if !slices.Equal(cmds[0].Args, wantVenvArgs) {
		t.Fatalf("cmd[0].Args = %v, want %v", cmds[0].Args, wantVenvArgs)
	}
	if !hasEnv(cmds[0].Env, "UV_PYTHON_INSTALL_MIRROR=https://mirror.example/python") {
		t.Fatalf("cmd[0].Env missing UV_PYTHON_INSTALL_MIRROR: %v", cmds[0].Env)
	}

	wantInstall := []string{
		"pip", "install",
		"--python", filepath.Join("/data/runtime/mlx-venv", "bin", "python"),
		"--index-url", TsinghuaPyPIIndexURL,
		"mlx-lm[train]", "huggingface_hub", "transformers", "pyyaml",
	}
	if !slices.Equal(cmds[1].Args, wantInstall) {
		t.Fatalf("cmd[1].Args = %v, want %v", cmds[1].Args, wantInstall)
	}
	if !hasEnv(cmds[1].Env, "UV_PYTHON_INSTALL_MIRROR=https://mirror.example/python") {
		t.Fatalf("cmd[1].Env missing UV_PYTHON_INSTALL_MIRROR: %v", cmds[1].Env)
	}

	// Default mirror with upgrade enabled.
	upgradeCmds := BuildMLXVenvCmds("/app/uv", "/data/runtime/mlx-venv", "default", "", true, []string{"PATH=/usr/bin"})
	if slices.Contains(upgradeCmds[1].Args, "--index-url") {
		t.Fatalf("unexpected --index-url for default mirror: %v", upgradeCmds[1].Args)
	}
	if !slices.Contains(upgradeCmds[1].Args, "--upgrade") {
		t.Fatalf("expected --upgrade in %v", upgradeCmds[1].Args)
	}
	if hasEnvPrefix(upgradeCmds[0].Env, "UV_PYTHON_INSTALL_MIRROR=") {
		t.Fatalf("unexpected UV_PYTHON_INSTALL_MIRROR: %v", upgradeCmds[0].Env)
	}
}

func TestBuildGGUFVenvCmds(t *testing.T) {
	t.Run("prefers nested requirements file", func(t *testing.T) {
		dir := t.TempDir()
		conv := writeFile(t, filepath.Join(dir, "convert_hf_to_gguf.py"), 0o644)
		req := writeFile(t, filepath.Join(dir, "requirements", "requirements-convert_hf_to_gguf.txt"), 0o644)

		cmds := BuildGGUFVenvCmds("/app/uv", "/data/runtime/gguf-venv", conv, "tsinghua", "https://mirror.example/py", []string{"PATH=/usr/bin"})
		if len(cmds) != 2 {
			t.Fatalf("expected 2 commands, got %d", len(cmds))
		}
		if strings.Contains(strings.Join(cmds[0].Args, " "), "mlx-venv") || strings.Contains(strings.Join(cmds[1].Args, " "), "mlx-venv") {
			t.Fatalf("gguf commands must not touch mlx-venv: %+v", cmds)
		}
		wantInstall := []string{
			"pip", "install",
			"--python", filepath.Join("/data/runtime/gguf-venv", "bin", "python"),
			"--index-url", TsinghuaPyPIIndexURL,
			"-r", req,
		}
		if !slices.Equal(cmds[1].Args, wantInstall) {
			t.Fatalf("cmd[1].Args = %v, want %v", cmds[1].Args, wantInstall)
		}
		if !hasEnv(cmds[0].Env, "UV_PYTHON_INSTALL_MIRROR=https://mirror.example/py") {
			t.Fatalf("missing UV_PYTHON_INSTALL_MIRROR: %v", cmds[0].Env)
		}
	})

	t.Run("falls back to explicit package list when no requirements file", func(t *testing.T) {
		cmds := BuildGGUFVenvCmds("/app/uv", "/data/runtime/gguf-venv", "", "default", "", []string{"PATH=/usr/bin"})
		wantInstall := []string{
			"pip", "install",
			"--python", filepath.Join("/data/runtime/gguf-venv", "bin", "python"),
			"gguf", "torch", "sentencepiece", "transformers", "protobuf", "numpy", "safetensors",
		}
		if !slices.Equal(cmds[1].Args, wantInstall) {
			t.Fatalf("cmd[1].Args = %v, want %v", cmds[1].Args, wantInstall)
		}
	})
}

func TestDetectAndUVPriorityAndHFEnv(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	if err := tokens.SetHFToken("hf_test_token_value_12345"); err != nil {
		t.Fatal(err)
	}

	appDir := filepath.Join(t.TempDir(), "MLXWorkbench.app", "Contents")
	exePath := writeFile(t, filepath.Join(appDir, "MacOS", "MLXWorkbench"), 0o755)
	bundledUV := writeFile(t, filepath.Join(appDir, "Resources", "bin", "uv"), 0o755)
	customUV := writeFile(t, filepath.Join(t.TempDir(), "custom-uv"), 0o755)
	systemUV := writeFile(t, filepath.Join(t.TempDir(), "system-uv"), 0o755)
	ollamaBin := writeFile(t, filepath.Join(t.TempDir(), "ollama"), 0o755)

	// Fake runtime_probe.py and fake mlx/gguf pythons.
	writeFile(t, filepath.Join(paths.ScriptsDir, "runtime_probe.py"), 0o644)
	writeFile(t, filepath.Join(paths.MLXVenvDir, "bin", "python"), 0o755)
	if err := os.WriteFile(filepath.Join(paths.MLXVenvDir, "bin", "python"), []byte("#!/bin/sh\necho '{\"python_version\":\"3.12.4\",\"arch\":\"arm64\",\"mlx_version\":\"0.22.0\",\"mlx_lm_version\":\"0.21.1\",\"hf_hub_version\":\"0.27.0\",\"transformers_version\":\"4.48.0\"}'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(paths.GGUFVenvDir, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(paths.GGUFVenvDir, "bin", "python"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	const gib = uint64(1024 * 1024 * 1024)
	svc := NewService(paths, store, tokens, task.NewManager(nil))
	svc.exePathFn = func() (string, error) { return exePath, nil }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "arm64",
			ChipName:      "Apple M4 Pro",
			TotalMemBytes: 24 * gib,
			FreeDiskBytes: 100 * gib,
		}, nil
	}
	svc.brewPrefixes = []string{t.TempDir()}
	svc.lookPathFn = func(file string) (string, error) {
		switch file {
		case "uv":
			return systemUV, nil
		case "ollama":
			return ollamaBin, nil
		default:
			return "", errors.New("not found")
		}
	}

	// 1. bundled beats custom and system.
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = customUV
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}
	st, err := svc.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect failed: %v", err)
	}
	if !st.ArchSupported || st.MemoryTier != "24gb" || st.TotalMemGB != 24 || st.FreeDiskGB != 100 {
		t.Fatalf("unexpected hardware status: %+v", st)
	}
	if st.UVSource != UVSourceBundled || st.UVPath != bundledUV {
		t.Fatalf("expected bundled uv, got source=%q path=%q", st.UVSource, st.UVPath)
	}
	if !st.MLXVenvReady || st.MLXLMVersion != "0.21.1" || st.MLXVersion != "0.22.0" || st.PythonVersion != "3.12.4" {
		t.Fatalf("unexpected mlx status: %+v", st)
	}
	if !st.GGUFVenvReady {
		t.Fatalf("expected GGUFVenvReady=true")
	}
	if st.OllamaPath != ollamaBin {
		t.Fatalf("expected OllamaPath=%q, got %q", ollamaBin, st.OllamaPath)
	}

	// 2. custom beats system when bundled is absent.
	svc.exePathFn = func() (string, error) { return filepath.Join(t.TempDir(), "missing"), nil }
	st, err = svc.Detect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.UVSource != UVSourceCustom || st.UVPath != customUV {
		t.Fatalf("expected custom uv, got source=%q path=%q", st.UVSource, st.UVPath)
	}

	// 3. system fallback when custom is empty.
	cfg.CustomUVPath = ""
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}
	st, err = svc.Detect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.UVSource != UVSourceSystem || st.UVPath != systemUV {
		t.Fatalf("expected system uv, got source=%q path=%q", st.UVSource, st.UVPath)
	}

	// 4. missing when none exist.
	svc.lookPathFn = func(string) (string, error) { return "", errors.New("not found") }
	st, err = svc.Detect(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.UVSource != UVSourceMissing || st.UVPath != "" {
		t.Fatalf("expected missing uv, got source=%q path=%q", st.UVSource, st.UVPath)
	}

	// Helper methods for downstream tasks.
	if got := svc.MLXPythonPath(); got != filepath.Join(paths.MLXVenvDir, "bin", "python") {
		t.Fatalf("MLXPythonPath = %q", got)
	}
	if got := svc.GGUFPythonPath(); got != filepath.Join(paths.GGUFVenvDir, "bin", "python") {
		t.Fatalf("GGUFPythonPath = %q", got)
	}
	hfEnv, err := svc.HFEnv()
	if err != nil {
		t.Fatalf("HFEnv failed: %v", err)
	}
	if !hasEnv(hfEnv, "HF_ENDPOINT="+config.DefaultHFEndpoint) {
		t.Fatalf("HFEnv missing HF_ENDPOINT: %v", hfEnv)
	}
	if !hasEnv(hfEnv, "HF_HUB_DISABLE_TELEMETRY=1") {
		t.Fatalf("HFEnv missing HF_HUB_DISABLE_TELEMETRY: %v", hfEnv)
	}
	if !hasEnv(hfEnv, "HF_TOKEN=hf_test_token_value_12345") {
		t.Fatalf("HFEnv missing HF_TOKEN: %v", hfEnv)
	}
}

func TestEnsureMLXVenvLogsAndErrorTranslation(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	fakeUV := filepath.Join(t.TempDir(), "uv")
	if err := os.WriteFile(fakeUV, []byte("#!/bin/sh\necho 'ReadTimeoutError: failed to download mlx-lm' >&2\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = fakeUV
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	var events []task.Event
	mgr := task.NewManager(func(ev task.Event) {
		events = append(events, ev)
	})
	svc := NewService(paths, store, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), mgr)
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }

	var logs []string
	err := svc.EnsureMLXVenv(context.Background(), "default", false, func(line string) {
		logs = append(logs, line)
	})
	if err == nil {
		t.Fatal("expected error from failing fake uv")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if appErr.Code != errorsx.CodeNetworkTimeout {
		t.Fatalf("expected code %q, got %q", errorsx.CodeNetworkTimeout, appErr.Code)
	}
	if !strings.Contains(appErr.UserMessage, "清华") {
		t.Fatalf("expected Chinese mirror hint in %q", appErr.UserMessage)
	}
	if len(logs) == 0 {
		t.Fatal("expected streamed logs via onLog")
	}
	foundEnvInstall := false
	for _, ev := range events {
		if ev.Kind == task.KindEnvInstall {
			foundEnvInstall = true
			break
		}
	}
	if !foundEnvInstall {
		t.Fatalf("expected task.KindEnvInstall event, got %+v", events)
	}
}

func TestEnsureGGUFVenvDoesNotTouchMLXVenv(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	fakeUV := filepath.Join(t.TempDir(), "uv")
	script := `#!/bin/sh
if [ "$1" = "venv" ]; then
  dest="$4"
  mkdir -p "$dest/bin"
  printf '#!/bin/sh\nexit 0\n' > "$dest/bin/python"
  chmod +x "$dest/bin/python"
  echo "created venv at $dest"
  exit 0
fi
echo "installed packages: $*"
exit 0
`
	if err := os.WriteFile(fakeUV, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = fakeUV
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	svc := NewService(paths, store, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), task.NewManager(nil))
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }

	if err := svc.EnsureGGUFVenv(context.Background(), "tsinghua", "", nil); err != nil {
		t.Fatalf("EnsureGGUFVenv failed: %v", err)
	}
	if _, err := os.Stat(svc.GGUFPythonPath()); err != nil {
		t.Fatalf("expected gguf venv python to exist: %v", err)
	}
	if _, err := os.Stat(paths.MLXVenvDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected mlx-venv to remain untouched/absent, got err=%v", err)
	}
}

func TestEnsureMLXVenvSkipsVenvCreateWhenPythonExists(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	writeFile(t, filepath.Join(paths.MLXVenvDir, "bin", "python"), 0o755)

	var recorded [][]string
	svc := NewService(paths, store, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), task.NewManager(nil))
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = writeFile(t, filepath.Join(t.TempDir(), "uv"), 0o755)
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, _ func(string, string)) error {
		recorded = append(recorded, spec.Args)
		return nil
	}

	if err := svc.EnsureMLXVenv(context.Background(), "tsinghua", true, nil); err != nil {
		t.Fatalf("EnsureMLXVenv failed: %v", err)
	}
	if len(recorded) != 1 || recorded[0][0] != "pip" || !slices.Contains(recorded[0], "--upgrade") {
		t.Fatalf("expected only pip install --upgrade, got %v", recorded)
	}
}

func TestEnsureVenvConcurrentMutexAndIndependence(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = writeFile(t, filepath.Join(t.TempDir(), "uv"), 0o755)
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	svc := NewService(paths, store, config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil), task.NewManager(nil))
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }

	started := make(chan struct{}, 1)
	release := make(chan struct{})
	svc.runProcessFn = func(_ context.Context, spec task.ProcessSpec, _ func(string, string)) error {
		if strings.Contains(strings.Join(spec.Args, " "), "mlx-venv") {
			select {
			case started <- struct{}{}:
			default:
			}
			<-release
		}
		return nil
	}

	mlxDone := make(chan error, 1)
	go func() {
		mlxDone <- svc.EnsureMLXVenv(context.Background(), "tsinghua", false, nil)
	}()

	<-started

	// Second concurrent MLX install must fail fast with busy AppError.
	err := svc.EnsureMLXVenv(context.Background(), "tsinghua", false, nil)
	if err == nil {
		t.Fatal("expected busy error on concurrent EnsureMLXVenv")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if !strings.Contains(appErr.UserMessage, "正在安装") {
		t.Fatalf("expected Chinese busy message, got %q", appErr.UserMessage)
	}

	// GGUF install must NOT be blocked by MLX install.
	if err := svc.EnsureGGUFVenv(context.Background(), "tsinghua", "", nil); err != nil {
		t.Fatalf("EnsureGGUFVenv should not be blocked by EnsureMLXVenv: %v", err)
	}

	close(release)
	if err := <-mlxDone; err != nil {
		t.Fatalf("first EnsureMLXVenv failed: %v", err)
	}
}

func TestDetectCanceledDoesNotOverwriteCachedStatus(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	store := config.NewStore(paths)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)

	writeFile(t, filepath.Join(paths.ScriptsDir, "runtime_probe.py"), 0o644)
	mlxPy := filepath.Join(paths.MLXVenvDir, "bin", "python")
	if err := os.MkdirAll(filepath.Dir(mlxPy), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mlxPy, []byte("#!/bin/sh\necho '{\"python_version\":\"3.12.4\",\"arch\":\"arm64\",\"mlx_version\":\"0.22.0\",\"mlx_lm_version\":\"0.21.1\",\"hf_hub_version\":\"0.27.0\",\"transformers_version\":\"4.48.0\"}'\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	const gib = uint64(1024 * 1024 * 1024)
	svc := NewService(paths, store, tokens, task.NewManager(nil))
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }
	svc.lookPathFn = func(string) (string, error) { return "", errors.New("not found") }
	svc.brewPrefixes = []string{t.TempDir()}
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "arm64",
			ChipName:      "Apple M4",
			TotalMemBytes: 16 * gib,
			FreeDiskBytes: 50 * gib,
		}, nil
	}

	first, err := svc.Detect(context.Background())
	if err != nil {
		t.Fatalf("initial Detect failed: %v", err)
	}
	if !first.MLXVenvReady {
		t.Fatalf("expected initial MLXVenvReady=true, got %+v", first)
	}

	// Replace probe python with a slow script that signals when started so canceling mid-probe is deterministic.
	marker := filepath.Join(t.TempDir(), "probe-started")
	slowScript := "#!/bin/sh\n: > '" + marker + "'\nsleep 5\n"
	if err := os.WriteFile(mlxPy, []byte(slowScript), 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := svc.Detect(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled from pre-canceled Detect, got %v", err)
	}

	ctxMid, cancelMid := context.WithCancel(context.Background())
	detectDone := make(chan error, 1)
	go func() {
		_, err := svc.Detect(ctxMid)
		detectDone <- err
	}()
	for {
		if _, err := os.Stat(marker); err == nil {
			break
		}
		select {
		case err := <-detectDone:
			t.Fatalf("Detect returned before probe started: %v", err)
		default:
		}
	}
	cancelMid()
	if err := <-detectDone; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled from mid-probe Detect, got %v", err)
	}

	cached := svc.cachedStatus()
	if cached == nil || !cached.MLXVenvReady || cached.MLXLMVersion != "0.21.1" {
		t.Fatalf("cached status should remain MLXVenvReady=true, got %+v", cached)
	}
}

func writeFile(t *testing.T, path string, mode os.FileMode) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("stub"), mode); err != nil {
		t.Fatal(err)
	}
	return path
}

func hasEnv(env []string, target string) bool {
	return slices.Contains(env, target)
}

func hasEnvPrefix(env []string, prefix string) bool {
	for _, entry := range env {
		if strings.HasPrefix(entry, prefix) {
			return true
		}
	}
	return false
}
