package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const (
	// DefaultHFEndpoint 默认 Hugging Face 镜像地址（国内镜像开箱即用）。
	DefaultHFEndpoint = "https://hf-mirror.com"
	// DefaultPyPIMirror 默认 PyPI 镜像源。
	DefaultPyPIMirror = "tsinghua"
	// DefaultAPIPort 默认本地 API 服务端口。
	DefaultAPIPort = 8080
	// DefaultPreferredGPUIndex 默认 GPU 选择策略（-1 表示自动选择）。
	DefaultPreferredGPUIndex = -1
)

// Settings 保存应用级用户设置（持久化到 settings.json）。
type Settings struct {
	HFEndpoint          string   `json:"hf_endpoint"`
	PyPIMirror          string   `json:"pypi_mirror"`
	PythonInstallMirror string   `json:"python_install_mirror"`
	ArtifactsRoot       string   `json:"artifacts_root"`
	HFCacheDirs         []string `json:"hf_cache_dirs"`
	CustomLlamaCPPDir   string   `json:"custom_llama_cpp_dir"`
	CustomUVPath        string   `json:"custom_uv_path"`
	DefaultPort         int      `json:"default_port"`
	OnboardingDone      bool     `json:"onboarding_done"`
	PreferredProvider   string   `json:"preferred_provider"`
	PreferredGPUIndex   int      `json:"preferred_gpu_index"`
	ExperimentalQLoRA   bool     `json:"experimental_qlora"`
	PyTorchIndexURL     string   `json:"pytorch_index_url"`
}

// UnmarshalJSON 在反序列化旧版 settings.json 时区分缺失的 preferred_gpu_index 与显式 0：
// 字段缺失或为 null 时默认回填为 -1（自动选择），显式 0 保持不变。
func (s *Settings) UnmarshalJSON(data []byte) error {
	type settingsAlias Settings
	raw := struct {
		settingsAlias
		PreferredGPUIndex *int `json:"preferred_gpu_index"`
	}{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*s = Settings(raw.settingsAlias)
	if raw.PreferredGPUIndex == nil {
		s.PreferredGPUIndex = DefaultPreferredGPUIndex
	} else {
		s.PreferredGPUIndex = *raw.PreferredGPUIndex
	}
	return nil
}

// DefaultSettings 返回基于路径配置的默认设置。
func DefaultSettings(paths Paths) Settings {
	return Settings{
		HFEndpoint:          DefaultHFEndpoint,
		PyPIMirror:          DefaultPyPIMirror,
		PythonInstallMirror: "",
		ArtifactsRoot:       paths.DefaultArtifactsDir,
		HFCacheDirs:         []string{paths.DefaultHFCacheDir},
		DefaultPort:         DefaultAPIPort,
		OnboardingDone:      false,
		PreferredProvider:   "",
		PreferredGPUIndex:   DefaultPreferredGPUIndex,
		ExperimentalQLoRA:   false,
		PyTorchIndexURL:     "",
	}
}

// Store 负责线程安全地加载与原子写入 settings.json。
type Store struct {
	mu    sync.Mutex
	paths Paths
}

// NewStore 创建基于 paths.SettingsPath 的配置存储实例。
func NewStore(paths Paths) *Store {
	return &Store{paths: paths}
}

// Load 读取设置文件；若文件不存在则返回默认设置。
func (s *Store) Load() (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	defaults := DefaultSettings(s.paths)
	data, err := os.ReadFile(s.paths.SettingsPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return defaults, nil
		}
		return Settings{}, fmt.Errorf("read settings: %w", err)
	}

	var cfg Settings
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Settings{}, fmt.Errorf("parse settings: %w", err)
	}
	return normalizeSettings(cfg, defaults), nil
}

// Save 校验并原子保存设置到 settings.json。
func (s *Store) Save(cfg Settings) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	defaults := DefaultSettings(s.paths)
	normalized := normalizeSettings(cfg, defaults)

	if normalized.PyPIMirror != "default" && normalized.PyPIMirror != "tsinghua" {
		return fmt.Errorf("invalid pypi_mirror %q: must be \"default\" or \"tsinghua\"", normalized.PyPIMirror)
	}
	if err := validateEndpointURL("hf_endpoint", normalized.HFEndpoint); err != nil {
		return err
	}
	if normalized.PythonInstallMirror != "" {
		if err := validateEndpointURL("python_install_mirror", normalized.PythonInstallMirror); err != nil {
			return err
		}
	}
	if normalized.DefaultPort < 1 || normalized.DefaultPort > 65535 {
		return fmt.Errorf("invalid default_port %d: must be between 1 and 65535", normalized.DefaultPort)
	}
	if !isValidPreferredProvider(normalized.PreferredProvider) {
		return fmt.Errorf("invalid preferred_provider %q: must be one of \"\", \"cuda\", \"xpu\", \"rocm\", \"directml\", \"cpu\"", normalized.PreferredProvider)
	}
	if normalized.PreferredGPUIndex < -1 {
		return fmt.Errorf("invalid preferred_gpu_index %d: must be -1 (auto) or >= 0", normalized.PreferredGPUIndex)
	}
	if normalized.PyTorchIndexURL != "" {
		if err := validateEndpointURL("pytorch_index_url", normalized.PyTorchIndexURL); err != nil {
			return err
		}
	}

	data, err := json.MarshalIndent(normalized, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal settings: %w", err)
	}
	data = append(data, '\n')
	return writeFileAtomic(s.paths.SettingsPath, data, 0o644)
}

func isValidPreferredProvider(provider string) bool {
	switch provider {
	case "", "cuda", "xpu", "rocm", "directml", "cpu":
		return true
	default:
		return false
	}
}

func validateEndpointURL(fieldName, raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("invalid %s %q: must be a valid http or https URL", fieldName, raw)
	}
	return nil
}

func normalizeSettings(cfg Settings, defaults Settings) Settings {
	cfg.HFEndpoint = strings.TrimSpace(cfg.HFEndpoint)
	if cfg.HFEndpoint == "" {
		cfg.HFEndpoint = defaults.HFEndpoint
	}
	cfg.PyPIMirror = strings.TrimSpace(cfg.PyPIMirror)
	if cfg.PyPIMirror == "" {
		cfg.PyPIMirror = defaults.PyPIMirror
	}
	cfg.PythonInstallMirror = strings.TrimSpace(cfg.PythonInstallMirror)
	cfg.ArtifactsRoot = strings.TrimSpace(cfg.ArtifactsRoot)
	if cfg.ArtifactsRoot == "" {
		cfg.ArtifactsRoot = defaults.ArtifactsRoot
	}
	cfg.CustomLlamaCPPDir = strings.TrimSpace(cfg.CustomLlamaCPPDir)
	cfg.CustomUVPath = strings.TrimSpace(cfg.CustomUVPath)
	cfg.PreferredProvider = strings.ToLower(strings.TrimSpace(cfg.PreferredProvider))
	cfg.PyTorchIndexURL = strings.TrimSpace(cfg.PyTorchIndexURL)

	dirs := make([]string, 0, len(cfg.HFCacheDirs))
	for _, d := range cfg.HFCacheDirs {
		if trimmed := strings.TrimSpace(d); trimmed != "" {
			dirs = append(dirs, trimmed)
		}
	}
	if len(dirs) == 0 {
		dirs = append([]string(nil), defaults.HFCacheDirs...)
	}
	cfg.HFCacheDirs = dirs

	if cfg.DefaultPort == 0 {
		cfg.DefaultPort = defaults.DefaultPort
	}
	return cfg
}

func writeFileAtomic(targetPath string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(targetPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("mkdir %q: %w", dir, err)
	}

	tmp, err := os.CreateTemp(dir, "."+filepath.Base(targetPath)+".*.tmp")
	if err != nil {
		return fmt.Errorf("create temp file: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write temp file: %w", err)
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("chmod temp file: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("sync temp file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temp file: %w", err)
	}
	if err := os.Rename(tmpPath, targetPath); err != nil {
		return fmt.Errorf("rename temp file to %q: %w", targetPath, err)
	}
	cleanup = false
	return nil
}
