package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const appFolderName = "MLXWorkbench"

// Paths 描述应用固定元目录、运行环境路径及默认产物/缓存路径。
// DBPath、SettingsPath、ScriptsDir、MLXVenvDir、GGUFVenvDir、KBVenvDir、KBModelsDir 始终固定在
// ~/Library/Application Support/MLXWorkbench/ 下，不随 ArtifactsRoot 变化。
type Paths struct {
	AppSupportDir       string `json:"app_support_dir"`
	DBPath              string `json:"db_path"`
	SettingsPath        string `json:"settings_path"`
	ScriptsDir          string `json:"scripts_dir"`
	RuntimeDir          string `json:"runtime_dir"`
	MLXVenvDir          string `json:"mlx_venv_dir"`
	GGUFVenvDir         string `json:"gguf_venv_dir"`
	KBVenvDir           string `json:"kb_venv_dir"`
	KBModelsDir         string `json:"kb_models_dir"`
	DefaultArtifactsDir string `json:"default_artifacts_dir"`
	DefaultHFCacheDir   string `json:"default_hf_cache_dir"`
}

// ResolvePaths 基于当前用户主目录解析应用路径。
func ResolvePaths() (Paths, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Paths{}, fmt.Errorf("resolve user home dir: %w", err)
	}
	return PathsForHome(home), nil
}

// PathsForHome 基于指定主目录构建完整路径集合（便于测试隔离）。
func PathsForHome(home string) Paths {
	appSupport := filepath.Join(home, "Library", "Application Support", appFolderName)
	runtimeDir := filepath.Join(appSupport, "runtime")
	return Paths{
		AppSupportDir:       appSupport,
		DBPath:              filepath.Join(appSupport, "app.db"),
		SettingsPath:        filepath.Join(appSupport, "settings.json"),
		ScriptsDir:          filepath.Join(appSupport, "scripts"),
		RuntimeDir:          runtimeDir,
		MLXVenvDir:          filepath.Join(runtimeDir, "mlx-venv"),
		GGUFVenvDir:         filepath.Join(runtimeDir, "gguf-venv"),
		KBVenvDir:           filepath.Join(runtimeDir, "kb-venv"),
		KBModelsDir:         filepath.Join(runtimeDir, "kb-models"),
		DefaultArtifactsDir: filepath.Join(appSupport, "artifacts"),
		DefaultHFCacheDir:   filepath.Join(home, ".cache", "huggingface", "hub"),
	}
}

func (p Paths) resolveArtifactsRoot(artifactsRoot string) string {
	trimmed := strings.TrimSpace(artifactsRoot)
	if trimmed == "" {
		return p.DefaultArtifactsDir
	}
	return trimmed
}

// DatasetsDir 返回指定产物根目录下的 datasets 目录路径。
func (p Paths) DatasetsDir(artifactsRoot string) string {
	return filepath.Join(p.resolveArtifactsRoot(artifactsRoot), "datasets")
}

// RunsDir 返回指定产物根目录下的 runs 目录路径。
func (p Paths) RunsDir(artifactsRoot string) string {
	return filepath.Join(p.resolveArtifactsRoot(artifactsRoot), "runs")
}

// AdaptersDir 返回指定产物根目录下的 adapters 目录路径。
func (p Paths) AdaptersDir(artifactsRoot string) string {
	return filepath.Join(p.resolveArtifactsRoot(artifactsRoot), "adapters")
}

// ExportsDir 返回指定产物根目录下的 exports 目录路径。
func (p Paths) ExportsDir(artifactsRoot string) string {
	return filepath.Join(p.resolveArtifactsRoot(artifactsRoot), "exports")
}

// IsProtectedPath 判断 target 是否命中系统关键目录、用户主目录、应用支持目录、产物根目录或其祖先目录。
// extraPaths 可传入调用方动态配置的受保护目录（如 runs / adapters / exports）。
func (p Paths) IsProtectedPath(target string, extraPaths ...string) bool {
	trimmed := strings.TrimSpace(target)
	if trimmed == "" || trimmed == "." {
		return true
	}
	cleanTarget := filepath.Clean(trimmed)
	if cleanTarget == "." || cleanTarget == "/" {
		return true
	}

	protected := []string{
		"/",
		"/System",
		"/Applications",
		"/Library",
		"/Users",
		"/bin",
		"/usr",
		"/etc",
		"/var",
		"/private/etc",
		"/private/var",
		p.AppSupportDir,
		p.DefaultArtifactsDir,
	}
	if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
		protected = append(protected, home)
	}
	protected = append(protected, extraPaths...)

	for _, root := range protected {
		trimmedRoot := strings.TrimSpace(root)
		if trimmedRoot == "" {
			continue
		}
		cleanRoot := filepath.Clean(trimmedRoot)
		if cleanRoot == "" || cleanRoot == "." {
			continue
		}
		if IsSameOrAncestor(cleanTarget, cleanRoot) {
			return true
		}
	}
	return false
}

// IsSameOrAncestor 判断 candidate 是否等于 target 或为其祖先目录。
func IsSameOrAncestor(candidate, target string) bool {
	cleanCand := filepath.Clean(candidate)
	cleanTarget := filepath.Clean(target)
	if cleanCand == cleanTarget {
		return true
	}
	if cleanCand == "/" {
		return strings.HasPrefix(cleanTarget, "/")
	}
	rel, err := filepath.Rel(cleanCand, cleanTarget)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel))
}

// EnsureDirs 创建应用运行所需的基础目录。
// 不预先创建 mlx-venv、gguf-venv 与 kb-venv 空目录，避免干扰 uv venv 创建与就绪检测；
// KBModelsDir 的父目录 runtime 由本函数确保存在，模型目录在下载时按需创建。
func EnsureDirs(p Paths) error {
	dirs := []string{
		p.AppSupportDir,
		p.ScriptsDir,
		p.RuntimeDir,
		p.DefaultArtifactsDir,
		p.DatasetsDir(""),
		p.RunsDir(""),
		p.AdaptersDir(""),
		p.ExportsDir(""),
	}
	for _, dir := range dirs {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create dir %q: %w", dir, err)
		}
	}
	return nil
}
