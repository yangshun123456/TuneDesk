package config

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
)

const appFolderName = "MLXWorkbench"

// Paths 描述应用固定元目录、运行环境路径及默认产物/缓存路径。
// 在 macOS 下固定位于 ~/Library/Application Support/MLXWorkbench/，
// 在 Windows 下固定位于 %LOCALAPPDATA%\MLXWorkbench\，不随 ArtifactsRoot 变化。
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
	TorchVenvDir        string `json:"torch_venv_dir"`
	GGUFToolsDir        string `json:"gguf_tools_dir"`
	ASRVenvDir          string `json:"asr_venv_dir"`
	ASRModelsDir        string `json:"asr_models_dir"`
	TTSVenvDir          string `json:"tts_venv_dir"`
	TTSModelsDir        string `json:"tts_models_dir"`
	TTSOutputsDir       string `json:"tts_outputs_dir"`
	VLMVenvDir          string `json:"vlm_venv_dir"`
	MLXAudioVenvDir     string `json:"mlx_audio_venv_dir"`
	QwenAudioVenvDir    string `json:"qwen_audio_venv_dir"`
	ChatImagesDir       string `json:"chat_images_dir"`
	DefaultArtifactsDir string `json:"default_artifacts_dir"`
	DefaultHFCacheDir   string `json:"default_hf_cache_dir"`
}

// ResolvePaths 基于当前操作系统和环境变量解析应用路径。
func ResolvePaths() (Paths, error) {
	return resolvePaths()
}

// PathsForHome 基于指定主目录构建当前平台的完整路径集合（便于测试隔离）。
func PathsForHome(home string) Paths {
	return PathsForPlatform(runtime.GOOS, home, "", os.Getenv("HF_HOME"))
}

// PathsForPlatform 基于显式操作系统与环境变量参数构建完整路径集合，便于在 macOS 上确定性地测试 Windows 路径。
func PathsForPlatform(goos, home, localAppData, hfHome string) Paths {
	var appSupport string
	switch goos {
	case "windows":
		baseLocal := strings.TrimSpace(localAppData)
		if baseLocal == "" {
			baseLocal = joinForOS(goos, home, "AppData", "Local")
		}
		appSupport = joinForOS(goos, baseLocal, appFolderName)
	case "darwin":
		appSupport = joinForOS(goos, home, "Library", "Application Support", appFolderName)
	default:
		appSupport = joinForOS(goos, home, ".local", "share", appFolderName)
	}

	runtimeDir := joinForOS(goos, appSupport, "runtime")
	defaultArtifactsDir := joinForOS(goos, appSupport, "artifacts")
	defaultHFCache := joinForOS(goos, home, ".cache", "huggingface", "hub")
	if trimmedHF := strings.TrimSpace(hfHome); trimmedHF != "" {
		defaultHFCache = joinForOS(goos, trimmedHF, "hub")
	}

	return Paths{
		AppSupportDir:       appSupport,
		DBPath:              joinForOS(goos, appSupport, "app.db"),
		SettingsPath:        joinForOS(goos, appSupport, "settings.json"),
		ScriptsDir:          joinForOS(goos, appSupport, "scripts"),
		RuntimeDir:          runtimeDir,
		MLXVenvDir:          joinForOS(goos, runtimeDir, "mlx-venv"),
		GGUFVenvDir:         joinForOS(goos, runtimeDir, "gguf-venv"),
		KBVenvDir:           joinForOS(goos, runtimeDir, "kb-venv"),
		KBModelsDir:         joinForOS(goos, runtimeDir, "kb-models"),
		TorchVenvDir:        joinForOS(goos, runtimeDir, "torch-venv"),
		GGUFToolsDir:        joinForOS(goos, runtimeDir, "gguf-tools"),
		ASRVenvDir:          joinForOS(goos, runtimeDir, "asr-venv"),
		ASRModelsDir:        joinForOS(goos, runtimeDir, "asr-models"),
		TTSVenvDir:          joinForOS(goos, runtimeDir, "tts-venv"),
		TTSModelsDir:        joinForOS(goos, runtimeDir, "tts-models"),
		TTSOutputsDir:       joinForOS(goos, defaultArtifactsDir, "tts"),
		VLMVenvDir:          joinForOS(goos, runtimeDir, "vlm-venv"),
		MLXAudioVenvDir:     joinForOS(goos, runtimeDir, "mlx-audio-venv"),
		QwenAudioVenvDir:    joinForOS(goos, runtimeDir, "qwen-audio-venv"),
		ChatImagesDir:       joinForOS(goos, defaultArtifactsDir, "chat-images"),
		DefaultArtifactsDir: defaultArtifactsDir,
		DefaultHFCacheDir:   defaultHFCache,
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
	allExtra := make([]string, 0, len(extraPaths)+3)
	allExtra = append(allExtra, p.AppSupportDir, p.DefaultArtifactsDir)
	if home, err := os.UserHomeDir(); err == nil && strings.TrimSpace(home) != "" {
		allExtra = append(allExtra, home)
	}
	allExtra = append(allExtra, extraPaths...)
	return IsProtectedPathForOS(runtime.GOOS, target, allExtra...)
}

// IsProtectedPathForOS 按指定操作系统规则判断 target 是否命中系统关键目录或 extraPaths 中任一目录（含祖先目录）。
// 在 Windows 下会执行大小写不敏感与反斜杠/正斜杠归一化比较。
func IsProtectedPathForOS(goos, target string, extraPaths ...string) bool {
	trimmed := strings.TrimSpace(target)
	if trimmed == "" || trimmed == "." {
		return true
	}

	var cleanTarget string
	var protected []string
	if goos == "windows" {
		cleanTarget = cleanWindowsPath(trimmed)
		if cleanTarget == "" || cleanTarget == "." || cleanTarget == `\` || isWindowsDriveRoot(cleanTarget) || isWindowsBareUNCRoot(cleanTarget) {
			return true
		}
		protected = []string{
			`C:\`,
			`C:\Windows`,
			`C:\Program Files`,
			`C:\Program Files (x86)`,
			`C:\ProgramData`,
			`C:\Users`,
		}
		if runtime.GOOS == "windows" {
			if sysDrive := strings.TrimSpace(os.Getenv("SystemDrive")); sysDrive != "" {
				protected = append(protected, sysDrive+`\`)
			}
			for _, envKey := range []string{"SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"} {
				if v := strings.TrimSpace(os.Getenv(envKey)); v != "" {
					protected = append(protected, v)
				}
			}
		}
	} else {
		cleanTarget = cleanPOSIXPath(trimmed)
		if cleanTarget == "." || cleanTarget == "/" {
			return true
		}
		protected = []string{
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
		}
	}
	protected = append(protected, extraPaths...)

	for _, root := range protected {
		trimmedRoot := strings.TrimSpace(root)
		if trimmedRoot == "" {
			continue
		}
		cleanRoot := cleanForOS(goos, trimmedRoot)
		if cleanRoot == "" || cleanRoot == "." {
			continue
		}
		if IsSameOrAncestorForOS(goos, cleanTarget, cleanRoot) {
			return true
		}
	}
	return false
}

// IsSameOrAncestor 判断 candidate 是否等于 target 或为其祖先目录。
func IsSameOrAncestor(candidate, target string) bool {
	return IsSameOrAncestorForOS(runtime.GOOS, candidate, target)
}

// IsSameOrAncestorForOS 按指定操作系统规则判断 candidate 是否等于 target 或为其祖先目录。
func IsSameOrAncestorForOS(goos, candidate, target string) bool {
	if goos == "windows" {
		candNorm := strings.ToLower(strings.ReplaceAll(cleanWindowsPath(candidate), `\`, "/"))
		targetNorm := strings.ToLower(strings.ReplaceAll(cleanWindowsPath(target), `\`, "/"))
		if candNorm == targetNorm {
			return true
		}
		if strings.HasSuffix(candNorm, "/") {
			return strings.HasPrefix(targetNorm, candNorm)
		}
		return strings.HasPrefix(targetNorm, candNorm+"/")
	}

	cleanCand := cleanPOSIXPath(candidate)
	cleanTarget := cleanPOSIXPath(target)
	if cleanCand == cleanTarget {
		return true
	}
	if cleanCand == "/" {
		return strings.HasPrefix(cleanTarget, "/")
	}
	if strings.HasPrefix(cleanCand, "/") != strings.HasPrefix(cleanTarget, "/") {
		return false
	}
	if cleanCand == "." {
		return cleanTarget != ".." && !strings.HasPrefix(cleanTarget, "../")
	}
	return strings.HasPrefix(cleanTarget, strings.TrimSuffix(cleanCand, "/")+"/")
}

// EnsureDirs 创建应用运行所需的基础目录。
// 不预先创建 mlx-venv、gguf-venv、kb-venv、torch-venv、asr-venv、tts-venv、vlm-venv、mlx-audio-venv、qwen-audio-venv 与 gguf-tools 空目录，避免干扰 uv venv 创建与就绪检测；
// KBModelsDir / ASRModelsDir / TTSModelsDir 的父目录 runtime 由本函数确保存在，模型目录在下载时按需创建。
func EnsureDirs(p Paths) error {
	dirs := []string{
		p.AppSupportDir,
		p.ScriptsDir,
		p.RuntimeDir,
		p.DefaultArtifactsDir,
		p.TTSOutputsDir,
		p.ChatImagesDir,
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

func joinForOS(goos string, elems ...string) string {
	if goos == "windows" {
		parts := make([]string, 0, len(elems))
		for _, elem := range elems {
			e := strings.ReplaceAll(strings.TrimSpace(elem), "/", `\`)
			if e == "" {
				continue
			}
			parts = append(parts, e)
		}
		if len(parts) == 0 {
			return ""
		}
		return cleanWindowsPath(strings.Join(parts, `\`))
	}
	if goos == runtime.GOOS {
		return filepath.Join(elems...)
	}
	return path.Join(elems...)
}

func cleanForOS(goos, raw string) string {
	if goos == "windows" {
		return cleanWindowsPath(raw)
	}
	return cleanPOSIXPath(raw)
}

func cleanPOSIXPath(raw string) string {
	if runtime.GOOS != "windows" {
		return filepath.Clean(raw)
	}
	return path.Clean(strings.ReplaceAll(raw, `\`, "/"))
}

func cleanWindowsPath(raw string) string {
	s := strings.ReplaceAll(strings.TrimSpace(raw), "/", `\`)
	if s == "" {
		return "."
	}

	// 将扩展长度路径前缀归一化为标准盘符或 UNC 路径，避免绕过保护与祖先校验
	if strings.HasPrefix(s, `\\?\`) || strings.HasPrefix(s, `\\.\`) {
		rest := s[4:]
		if len(rest) >= 4 && strings.EqualFold(rest[:4], `UNC\`) {
			s = `\\` + rest[4:]
		} else if len(rest) >= 3 && isASCIIAlpha(rest[0]) && rest[1] == ':' && rest[2] == '\\' {
			s = rest
		}
	}

	// 处理盘符前缀（如 C:\... 或 C:relative）
	if len(s) >= 2 && isASCIIAlpha(s[0]) && s[1] == ':' {
		drive := s[:2]
		rest := s[2:]
		if strings.HasPrefix(rest, `\`) {
			cleaned := path.Clean("/" + strings.ReplaceAll(rest, `\`, "/"))
			trimmed := strings.TrimPrefix(cleaned, "/")
			if trimmed == "" {
				return drive + `\`
			}
			return drive + `\` + strings.ReplaceAll(trimmed, "/", `\`)
		}
		if rest == "" {
			return drive
		}
		cleaned := path.Clean(strings.ReplaceAll(rest, `\`, "/"))
		return drive + strings.ReplaceAll(cleaned, "/", `\`)
	}

	// 处理 UNC 路径（如 \\server\share\dir）
	if strings.HasPrefix(s, `\\`) {
		parts := make([]string, 0, 4)
		for _, seg := range strings.Split(s[2:], `\`) {
			if seg != "" {
				parts = append(parts, seg)
			}
		}
		if len(parts) >= 2 {
			prefix := `\\` + parts[0] + `\` + parts[1] + `\`
			if len(parts) == 2 {
				return prefix
			}
			cleaned := path.Clean("/" + strings.Join(parts[2:], "/"))
			trimmed := strings.TrimPrefix(cleaned, "/")
			if trimmed == "" {
				return prefix
			}
			return prefix + strings.ReplaceAll(trimmed, "/", `\`)
		}
		if len(parts) == 1 {
			return `\\` + parts[0]
		}
		return `\\`
	}

	if strings.HasPrefix(s, `\`) {
		cleaned := path.Clean("/" + strings.ReplaceAll(s, `\`, "/"))
		return strings.ReplaceAll(cleaned, "/", `\`)
	}

	cleaned := path.Clean(strings.ReplaceAll(s, `\`, "/"))
	return strings.ReplaceAll(cleaned, "/", `\`)
}

func isWindowsDriveRoot(p string) bool {
	return len(p) == 3 && isASCIIAlpha(p[0]) && p[1] == ':' && p[2] == '\\'
}

// isWindowsBareUNCRoot 判断已归一化的 Windows 路径是否为裸 UNC 根（\\、\\server 或 \\server\share\）。
func isWindowsBareUNCRoot(p string) bool {
	if !strings.HasPrefix(p, `\\`) {
		return false
	}
	trimmed := strings.TrimSuffix(p[2:], `\`)
	if trimmed == "" {
		return true
	}
	parts := strings.Split(trimmed, `\`)
	return len(parts) <= 2
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}
