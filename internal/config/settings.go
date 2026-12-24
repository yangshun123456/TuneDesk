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

	data, err := json.MarshalIndent(normalized, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal settings: %w", err)
	}
	data = append(data, '\n')
	return writeFileAtomic(s.paths.SettingsPath, data, 0o644)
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
