package config

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestResolvePathsAndEnsureDirs(t *testing.T) {
	home := t.TempDir()
	p := PathsForHome(home)

	wantSupport := filepath.Join(home, "Library", "Application Support", "MLXWorkbench")
	if p.AppSupportDir != wantSupport {
		t.Fatalf("AppSupportDir = %q, want %q", p.AppSupportDir, wantSupport)
	}
	if p.DBPath != filepath.Join(wantSupport, "app.db") {
		t.Fatalf("DBPath = %q, unexpected", p.DBPath)
	}
	if p.SettingsPath != filepath.Join(wantSupport, "settings.json") {
		t.Fatalf("SettingsPath = %q, unexpected", p.SettingsPath)
	}
	if p.ScriptsDir != filepath.Join(wantSupport, "scripts") {
		t.Fatalf("ScriptsDir = %q, unexpected", p.ScriptsDir)
	}
	if p.MLXVenvDir != filepath.Join(wantSupport, "runtime", "mlx-venv") {
		t.Fatalf("MLXVenvDir = %q, unexpected", p.MLXVenvDir)
	}
	if p.GGUFVenvDir != filepath.Join(wantSupport, "runtime", "gguf-venv") {
		t.Fatalf("GGUFVenvDir = %q, unexpected", p.GGUFVenvDir)
	}
	if p.KBVenvDir != filepath.Join(wantSupport, "runtime", "kb-venv") {
		t.Fatalf("KBVenvDir = %q, unexpected", p.KBVenvDir)
	}
	if p.KBModelsDir != filepath.Join(wantSupport, "runtime", "kb-models") {
		t.Fatalf("KBModelsDir = %q, unexpected", p.KBModelsDir)
	}
	if p.DefaultHFCacheDir != filepath.Join(home, ".cache", "huggingface", "hub") {
		t.Fatalf("DefaultHFCacheDir = %q, unexpected", p.DefaultHFCacheDir)
	}

	customRoot := filepath.Join(home, "external-ssd", "mlx-data")
	if got := p.DatasetsDir(customRoot); got != filepath.Join(customRoot, "datasets") {
		t.Fatalf("DatasetsDir = %q", got)
	}
	if got := p.RunsDir(customRoot); got != filepath.Join(customRoot, "runs") {
		t.Fatalf("RunsDir = %q", got)
	}
	if got := p.AdaptersDir(customRoot); got != filepath.Join(customRoot, "adapters") {
		t.Fatalf("AdaptersDir = %q", got)
	}
	if got := p.ExportsDir(customRoot); got != filepath.Join(customRoot, "exports") {
		t.Fatalf("ExportsDir = %q", got)
	}
	if got := p.DatasetsDir(""); got != filepath.Join(p.DefaultArtifactsDir, "datasets") {
		t.Fatalf("DatasetsDir(\"\") = %q, want under DefaultArtifactsDir %q", got, p.DefaultArtifactsDir)
	}

	if err := EnsureDirs(p); err != nil {
		t.Fatalf("EnsureDirs failed: %v", err)
	}
	for _, dir := range []string{
		p.AppSupportDir,
		p.ScriptsDir,
		p.RuntimeDir,
		p.DefaultArtifactsDir,
		p.DatasetsDir(""),
		p.RunsDir(""),
		p.AdaptersDir(""),
		p.ExportsDir(""),
	} {
		info, err := os.Stat(dir)
		if err != nil || !info.IsDir() {
			t.Fatalf("expected dir %q to exist: %v", dir, err)
		}
	}
	// venv 目录不应被提前创建成空目录，以免干扰 uv venv 创建与环境检测
	for _, venvDir := range []string{p.MLXVenvDir, p.GGUFVenvDir, p.KBVenvDir} {
		if _, err := os.Stat(venvDir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected venv dir %q not to be pre-created, err=%v", venvDir, err)
		}
	}
}

func TestResolvePathsUsesUserHome(t *testing.T) {
	p, err := ResolvePaths()
	if err != nil {
		t.Fatalf("ResolvePaths failed: %v", err)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir failed: %v", err)
	}
	want := filepath.Join(home, "Library", "Application Support", "MLXWorkbench")
	if p.AppSupportDir != want {
		t.Fatalf("AppSupportDir = %q, want %q", p.AppSupportDir, want)
	}
}

func TestSettingsDefaultsAndRoundTrip(t *testing.T) {
	home := t.TempDir()
	paths := PathsForHome(home)
	store := NewStore(paths)

	origDBPath := paths.DBPath
	origMLXVenvDir := paths.MLXVenvDir

	cfg, err := store.Load()
	if err != nil {
		t.Fatalf("Load default failed: %v", err)
	}
	if cfg.HFEndpoint != "https://hf-mirror.com" {
		t.Fatalf("HFEndpoint = %q, want https://hf-mirror.com", cfg.HFEndpoint)
	}
	if cfg.PyPIMirror != "tsinghua" {
		t.Fatalf("PyPIMirror = %q, want tsinghua", cfg.PyPIMirror)
	}
	if cfg.PythonInstallMirror != "" {
		t.Fatalf("PythonInstallMirror = %q, want empty", cfg.PythonInstallMirror)
	}
	if cfg.DefaultPort != 8080 {
		t.Fatalf("DefaultPort = %d, want 8080", cfg.DefaultPort)
	}
	if cfg.OnboardingDone {
		t.Fatalf("OnboardingDone = true, want false")
	}
	if cfg.ArtifactsRoot != paths.DefaultArtifactsDir {
		t.Fatalf("ArtifactsRoot = %q, want %q", cfg.ArtifactsRoot, paths.DefaultArtifactsDir)
	}
	if len(cfg.HFCacheDirs) != 1 || cfg.HFCacheDirs[0] != paths.DefaultHFCacheDir {
		t.Fatalf("HFCacheDirs = %v, want [%q]", cfg.HFCacheDirs, paths.DefaultHFCacheDir)
	}

	customArtifacts := filepath.Join(home, "big-disk", "artifacts")
	extraCache := filepath.Join(home, "extra-hf-cache")
	want := Settings{
		HFEndpoint:          "https://huggingface.co",
		PyPIMirror:          "default",
		PythonInstallMirror: "https://mirrors.example.com/python",
		ArtifactsRoot:       customArtifacts,
		HFCacheDirs:         []string{paths.DefaultHFCacheDir, extraCache},
		CustomLlamaCPPDir:   "/opt/custom/llama.cpp",
		CustomUVPath:        "/opt/custom/bin/uv",
		DefaultPort:         18080,
		OnboardingDone:      true,
	}
	if err := store.Save(want); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	// 修改 ArtifactsRoot 不应改变固定元目录和运行环境路径
	if paths.DBPath != origDBPath {
		t.Fatalf("DBPath changed: %q -> %q", origDBPath, paths.DBPath)
	}
	if paths.MLXVenvDir != origMLXVenvDir {
		t.Fatalf("MLXVenvDir changed: %q -> %q", origMLXVenvDir, paths.MLXVenvDir)
	}

	got, err := store.Load()
	if err != nil {
		t.Fatalf("Load after Save failed: %v", err)
	}
	if got.HFEndpoint != want.HFEndpoint ||
		got.PyPIMirror != want.PyPIMirror ||
		got.PythonInstallMirror != want.PythonInstallMirror ||
		got.ArtifactsRoot != want.ArtifactsRoot ||
		got.CustomLlamaCPPDir != want.CustomLlamaCPPDir ||
		got.CustomUVPath != want.CustomUVPath ||
		got.DefaultPort != want.DefaultPort ||
		got.OnboardingDone != want.OnboardingDone {
		t.Fatalf("round-trip mismatch:\ngot:  %+v\nwant: %+v", got, want)
	}
	if len(got.HFCacheDirs) != 2 || got.HFCacheDirs[0] != want.HFCacheDirs[0] || got.HFCacheDirs[1] != want.HFCacheDirs[1] {
		t.Fatalf("HFCacheDirs mismatch: got %v, want %v", got.HFCacheDirs, want.HFCacheDirs)
	}

	// 验证临时文件已清理
	entries, err := os.ReadDir(filepath.Dir(paths.SettingsPath))
	if err != nil {
		t.Fatalf("ReadDir failed: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "settings.json" {
		t.Fatalf("expected only settings.json in dir, got %v", entries)
	}
}

func TestSettingsSaveValidation(t *testing.T) {
	paths := PathsForHome(t.TempDir())
	store := NewStore(paths)

	badPort := DefaultSettings(paths)
	badPort.DefaultPort = 70000
	if err := store.Save(badPort); err == nil {
		t.Fatalf("expected error for invalid port 70000")
	}

	badMirror := DefaultSettings(paths)
	badMirror.PyPIMirror = "invalid"
	if err := store.Save(badMirror); err == nil {
		t.Fatalf("expected error for invalid pypi mirror")
	}

	for _, badURL := range []string{"ftp://example.com", "file:///etc/passwd", "not-a-url", "https://", "http://"} {
		cfg := DefaultSettings(paths)
		cfg.HFEndpoint = badURL
		if err := store.Save(cfg); err == nil {
			t.Fatalf("expected error for invalid hf_endpoint %q", badURL)
		}
		cfg2 := DefaultSettings(paths)
		cfg2.PythonInstallMirror = badURL
		if err := store.Save(cfg2); err == nil {
			t.Fatalf("expected error for invalid python_install_mirror %q", badURL)
		}
	}

	goodHTTP := DefaultSettings(paths)
	goodHTTP.HFEndpoint = "http://127.0.0.1:8000"
	goodHTTP.PythonInstallMirror = "https://mirrors.example.com/python"
	if err := store.Save(goodHTTP); err != nil {
		t.Fatalf("expected valid http/https URLs to save, got: %v", err)
	}
}

type fakeKeychain struct {
	data    map[string]string
	getErr  error
	setErr  error
	delErr  error
}

func (f *fakeKeychain) Get(service, account string) (string, error) {
	if f.getErr != nil {
		return "", f.getErr
	}
	v, ok := f.data[service+":"+account]
	if !ok {
		return "", ErrTokenNotFound
	}
	return v, nil
}

func (f *fakeKeychain) Set(service, account, value string) error {
	if f.setErr != nil {
		return f.setErr
	}
	if f.data == nil {
		f.data = map[string]string{}
	}
	f.data[service+":"+account] = value
	return nil
}

func (f *fakeKeychain) Delete(service, account string) error {
	if f.delErr != nil {
		return f.delErr
	}
	delete(f.data, service+":"+account)
	return nil
}

func TestTokenStoreFileFallbackMode0600(t *testing.T) {
	dir := t.TempDir()
	fallbackPath := filepath.Join(dir, "hf_token.json")
	kc := &fakeKeychain{
		getErr: errors.New("keychain unavailable"),
		setErr: errors.New("keychain unavailable"),
		delErr: ErrTokenNotFound,
	}
	ts := NewTokenStoreWithBackend(fallbackPath, kc)

	source, err := ts.SetHFTokenWithSource("hf_test_secret_fallback")
	if err != nil {
		t.Fatalf("SetHFTokenWithSource failed: %v", err)
	}
	if source != TokenSourceFile {
		t.Fatalf("source = %q, want %q", source, TokenSourceFile)
	}

	info, err := os.Stat(fallbackPath)
	if err != nil {
		t.Fatalf("Stat fallback file failed: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("fallback token file perm = %o, want 0600", perm)
	}

	token, err := ts.GetHFToken()
	if err != nil {
		t.Fatalf("GetHFToken failed: %v", err)
	}
	if token != "hf_test_secret_fallback" {
		t.Fatalf("token = %q, want %q", token, "hf_test_secret_fallback")
	}

	gotToken, gotSource, err := ts.GetHFTokenWithSource()
	if err != nil {
		t.Fatalf("GetHFTokenWithSource failed: %v", err)
	}
	if gotToken != "hf_test_secret_fallback" || gotSource != TokenSourceFile {
		t.Fatalf("got (%q, %q), want (hf_test_secret_fallback, %q)", gotToken, gotSource, TokenSourceFile)
	}

	if err := ts.DeleteHFToken(); err != nil {
		t.Fatalf("DeleteHFToken failed: %v", err)
	}
	if _, err := os.Stat(fallbackPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected fallback file removed, err=%v", err)
	}
}

func TestTokenStorePrefersKeychainAndClearsFallback(t *testing.T) {
	dir := t.TempDir()
	fallbackPath := filepath.Join(dir, "hf_token.json")
	kc := &fakeKeychain{}
	ts := NewTokenStoreWithBackend(fallbackPath, kc)

	// 先写入旧回退文件，确保切换到 Keychain 成功时会清理
	if err := os.WriteFile(fallbackPath, []byte(`{"hf_token":"stale"}`), 0o600); err != nil {
		t.Fatalf("seed fallback file: %v", err)
	}

	source, err := ts.SetHFTokenWithSource("hf_keychain_secret")
	if err != nil {
		t.Fatalf("SetHFTokenWithSource failed: %v", err)
	}
	if source != TokenSourceKeychain {
		t.Fatalf("source = %q, want %q", source, TokenSourceKeychain)
	}
	if _, err := os.Stat(fallbackPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale fallback file to be deleted, err=%v", err)
	}

	token, gotSource, err := ts.GetHFTokenWithSource()
	if err != nil {
		t.Fatalf("GetHFTokenWithSource failed: %v", err)
	}
	if token != "hf_keychain_secret" || gotSource != TokenSourceKeychain {
		t.Fatalf("got (%q, %q), want (hf_keychain_secret, %q)", token, gotSource, TokenSourceKeychain)
	}

	if err := ts.SetHFToken("hf_updated"); err != nil {
		t.Fatalf("SetHFToken failed: %v", err)
	}
	token, err = ts.GetHFToken()
	if err != nil || token != "hf_updated" {
		t.Fatalf("after update got (%q, %v), want (hf_updated, nil)", token, err)
	}

	if err := ts.DeleteHFToken(); err != nil {
		t.Fatalf("DeleteHFToken failed: %v", err)
	}
	token, gotSource, err = ts.GetHFTokenWithSource()
	if err != nil || token != "" || gotSource != "" {
		t.Fatalf("after delete got (%q, %q, %v), want empty", token, gotSource, err)
	}
}

func TestTokenStoreDeletePropagatesKeychainError(t *testing.T) {
	dir := t.TempDir()
	fallbackPath := filepath.Join(dir, "hf_token.json")
	if err := os.WriteFile(fallbackPath, []byte(`{"hf_token":"stale"}`), 0o600); err != nil {
		t.Fatalf("seed fallback file: %v", err)
	}

	delBoom := errors.New("keychain delete denied")
	kc := &fakeKeychain{
		data:   map[string]string{defaultKeychainService + ":" + defaultKeychainAccount: "hf_old"},
		delErr: delBoom,
	}
	ts := NewTokenStoreWithBackend(fallbackPath, kc)

	err := ts.DeleteHFToken()
	if !errors.Is(err, delBoom) {
		t.Fatalf("DeleteHFToken err = %v, want wrapping %v", err, delBoom)
	}
	if _, statErr := os.Stat(fallbackPath); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("expected fallback file still removed even when keychain delete fails, err=%v", statErr)
	}
}

func TestSettingsWindowsFieldsValidation(t *testing.T) {
	paths := PathsForHome(t.TempDir())
	store := NewStore(paths)

	defaults := DefaultSettings(paths)
	if defaults.PreferredGPUIndex != -1 {
		t.Fatalf("PreferredGPUIndex = %d, want -1", defaults.PreferredGPUIndex)
	}
	if defaults.PreferredProvider != "" {
		t.Fatalf("PreferredProvider = %q, want empty", defaults.PreferredProvider)
	}
	if defaults.ExperimentalQLoRA {
		t.Fatalf("ExperimentalQLoRA = true, want false")
	}
	if defaults.PyTorchIndexURL != "" {
		t.Fatalf("PyTorchIndexURL = %q, want empty", defaults.PyTorchIndexURL)
	}

	for _, badProvider := range []string{"tpu", "metal", "nvidia", "mps"} {
		cfg := DefaultSettings(paths)
		cfg.PreferredProvider = badProvider
		if err := store.Save(cfg); err == nil {
			t.Fatalf("expected error for invalid preferred_provider %q", badProvider)
		}
	}

	for _, badURL := range []string{"ftp://x", "file:///tmp/whl", "not-a-url", "https://", "http://"} {
		cfg := DefaultSettings(paths)
		cfg.PyTorchIndexURL = badURL
		if err := store.Save(cfg); err == nil {
			t.Fatalf("expected error for invalid pytorch_index_url %q", badURL)
		}
	}

	badGPU := DefaultSettings(paths)
	badGPU.PreferredGPUIndex = -2
	if err := store.Save(badGPU); err == nil {
		t.Fatalf("expected error for invalid preferred_gpu_index -2")
	}

	for _, provider := range []string{"", "cuda", "xpu", "rocm", "directml", "cpu", " CUDA "} {
		cfg := DefaultSettings(paths)
		cfg.PreferredProvider = provider
		cfg.PreferredGPUIndex = 0
		cfg.ExperimentalQLoRA = true
		cfg.PyTorchIndexURL = "https://download.pytorch.org/whl/cu124"
		if err := store.Save(cfg); err != nil {
			t.Fatalf("expected provider %q to save cleanly, got: %v", provider, err)
		}
		got, err := store.Load()
		if err != nil {
			t.Fatalf("Load after Save failed: %v", err)
		}
		wantProvider := provider
		if provider == " CUDA " {
			wantProvider = "cuda"
		}
		if got.PreferredProvider != wantProvider {
			t.Fatalf("PreferredProvider = %q, want %q", got.PreferredProvider, wantProvider)
		}
		if got.PreferredGPUIndex != 0 {
			t.Fatalf("PreferredGPUIndex = %d, want 0", got.PreferredGPUIndex)
		}
		if !got.ExperimentalQLoRA {
			t.Fatalf("ExperimentalQLoRA = false, want true")
		}
		if got.PyTorchIndexURL != cfg.PyTorchIndexURL {
			t.Fatalf("PyTorchIndexURL = %q, want %q", got.PyTorchIndexURL, cfg.PyTorchIndexURL)
		}
	}
}

func TestSettingsLegacyJSONDefaults(t *testing.T) {
	paths := PathsForHome(t.TempDir())
	store := NewStore(paths)

	legacy := []byte(`{
  "hf_endpoint": "https://hf-mirror.com",
  "pypi_mirror": "tsinghua",
  "default_port": 8080,
  "onboarding_done": true
}`)

	var direct Settings
	if err := json.Unmarshal(legacy, &direct); err != nil {
		t.Fatalf("json.Unmarshal legacy failed: %v", err)
	}
	if direct.PreferredGPUIndex != -1 {
		t.Fatalf("direct PreferredGPUIndex = %d, want -1", direct.PreferredGPUIndex)
	}
	if direct.PreferredProvider != "" {
		t.Fatalf("direct PreferredProvider = %q, want empty", direct.PreferredProvider)
	}
	if direct.ExperimentalQLoRA {
		t.Fatalf("direct ExperimentalQLoRA = true, want false")
	}
	if direct.PyTorchIndexURL != "" {
		t.Fatalf("direct PyTorchIndexURL = %q, want empty", direct.PyTorchIndexURL)
	}

	if err := os.MkdirAll(filepath.Dir(paths.SettingsPath), 0o755); err != nil {
		t.Fatalf("mkdir settings dir: %v", err)
	}
	if err := os.WriteFile(paths.SettingsPath, legacy, 0o644); err != nil {
		t.Fatalf("write legacy settings.json: %v", err)
	}
	loaded, err := store.Load()
	if err != nil {
		t.Fatalf("store.Load legacy failed: %v", err)
	}
	if loaded.PreferredGPUIndex != -1 {
		t.Fatalf("loaded PreferredGPUIndex = %d, want -1", loaded.PreferredGPUIndex)
	}

	// 显式为 0 时必须保持为 0（不可被覆盖为 -1）
	explicitZero := []byte(`{"hf_endpoint":"https://hf-mirror.com","preferred_gpu_index":0}`)
	var zeroCfg Settings
	if err := json.Unmarshal(explicitZero, &zeroCfg); err != nil {
		t.Fatalf("json.Unmarshal explicit 0 failed: %v", err)
	}
	if zeroCfg.PreferredGPUIndex != 0 {
		t.Fatalf("explicit 0 PreferredGPUIndex = %d, want 0", zeroCfg.PreferredGPUIndex)
	}
	if err := os.WriteFile(paths.SettingsPath, explicitZero, 0o644); err != nil {
		t.Fatalf("write explicit 0 settings.json: %v", err)
	}
	loadedZero, err := store.Load()
	if err != nil {
		t.Fatalf("store.Load explicit 0 failed: %v", err)
	}
	if loadedZero.PreferredGPUIndex != 0 {
		t.Fatalf("loaded explicit 0 PreferredGPUIndex = %d, want 0", loadedZero.PreferredGPUIndex)
	}

	// 显式 null 应回填为 -1
	explicitNull := []byte(`{"hf_endpoint":"https://hf-mirror.com","preferred_gpu_index":null}`)
	var nullCfg Settings
	if err := json.Unmarshal(explicitNull, &nullCfg); err != nil {
		t.Fatalf("json.Unmarshal explicit null failed: %v", err)
	}
	if nullCfg.PreferredGPUIndex != -1 {
		t.Fatalf("explicit null PreferredGPUIndex = %d, want -1", nullCfg.PreferredGPUIndex)
	}
}
