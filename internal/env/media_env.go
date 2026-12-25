package env

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

var (
	asrCorePackages = []string{"faster-whisper"}
	// misaki[zh] 必须作为独立 argv 元素传给 uv pip install，禁止经由 shell 拼接。
	ttsCorePackages = []string{"kokoro>=0.9.4", "misaki[zh]", "soundfile", "torch"}
	vlmCorePackages = []string{"mlx-vlm", "pillow", "transformers"}
)

const (
	vlmProbeScript = `import importlib.metadata as m, json, sys
try:
    ver = m.version("mlx-vlm")
    m.version("pillow")
    m.version("transformers")
    print(json.dumps({"ready": True, "version": ver}))
except m.PackageNotFoundError:
    print(json.dumps({"ready": False, "version": ""}))
    sys.exit(1)
`
	pillowProbeScript = `import importlib.metadata as m, sys
try:
    m.version("pillow")
    sys.exit(0)
except m.PackageNotFoundError:
    sys.exit(1)
`
)

type asrProbePayload struct {
	Event         string `json:"event"`
	FasterWhisper bool   `json:"faster_whisper"`
}

type ttsProbePayload struct {
	Event       string `json:"event"`
	Kokoro      bool   `json:"kokoro"`
	Soundfile   bool   `json:"soundfile"`
	EspeakFound bool   `json:"espeak_found"`
	EspeakPath  string `json:"espeak_path"`
}

type vlmProbePayload struct {
	Ready   bool   `json:"ready"`
	Version string `json:"version"`
}

// BuildASRVenvCmds 构造创建独立 ASR 虚拟环境（faster-whisper）的 uv 命令序列。
func BuildASRVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	return buildIsolatedMediaVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror, asrCorePackages, baseEnv)
}

// BuildTTSVenvCmds 构造创建独立 TTS 虚拟环境（kokoro + misaki[zh] + soundfile + torch）的 uv 命令序列。
func BuildTTSVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	return buildIsolatedMediaVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror, ttsCorePackages, baseEnv)
}

// BuildVLMVenvCmds 构造创建 macOS 独立 VLM 虚拟环境（mlx-vlm + pillow + transformers）的 uv 命令序列。
func BuildVLMVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	return buildIsolatedMediaVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror, vlmCorePackages, baseEnv)
}

// BuildTorchPillowCmds 构造在 Windows torch-venv 中按需补装 pillow 的 uv 命令序列，
// 通过 -c torch_constraints.txt 防止 GPU 版 torch 被降级或覆盖。
func BuildTorchPillowCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	env := buildTorchUVEnv(baseEnv, pythonInstallMirror)
	pythonPath := VenvPythonPathForOS("windows", venvDir)
	constraintsPath := joinTorchConstraintsPath(venvDir)

	installArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	installArgs = append(installArgs, "-c", constraintsPath, "pillow")

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

func buildIsolatedMediaVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, pkgs []string, baseEnv []string) []task.ProcessSpec {
	env := upsertEnv(buildUVEnv(baseEnv, pythonInstallMirror), map[string]string{
		"NO_COLOR": "1",
	})
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS(runtime.GOOS, venvDir)
	installArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	installArgs = append(installArgs, pkgs...)

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: env},
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

// FindEspeakNGForOS 在指定扩展目录与 PATH 列表中查找 espeak-ng 可执行文件。
func FindEspeakNGForOS(goos, pathEnv string, extraDirs []string) string {
	binName := "espeak-ng"
	if goos == "windows" {
		binName = "espeak-ng.exe"
	}

	dirs := make([]string, 0, len(extraDirs)+8)
	dirs = append(dirs, extraDirs...)
	if strings.TrimSpace(pathEnv) != "" {
		dirs = append(dirs, filepath.SplitList(pathEnv)...)
	}

	for _, dir := range dirs {
		trimmed := strings.TrimSpace(dir)
		if trimmed == "" {
			continue
		}
		candidate := filepath.Join(trimmed, binName)
		if IsExecutableFileForOS(goos, candidate) {
			return filepath.Clean(candidate)
		}
	}
	return ""
}

func defaultEspeakSearchDirs(goos string) []string {
	if goos == "windows" {
		var dirs []string
		for _, envKey := range []string{"ProgramFiles", "ProgramFiles(x86)"} {
			if base := strings.TrimSpace(os.Getenv(envKey)); base != "" {
				dirs = append(dirs, filepath.Join(base, "eSpeak NG"))
			}
		}
		if len(dirs) == 0 {
			dirs = []string{`C:\Program Files\eSpeak NG`, `C:\Program Files (x86)\eSpeak NG`}
		}
		return dirs
	}
	return []string{"/opt/homebrew/bin", "/usr/local/bin"}
}

// ASRPythonPath 返回独立 ASR 虚拟环境内的 Python 可执行文件路径。
func (s *Service) ASRPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.ASRVenvDir)
}

// TTSPythonPath 返回独立 TTS 虚拟环境内的 Python 可执行文件路径。
func (s *Service) TTSPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.TTSVenvDir)
}

// VLMPythonPath 返回独立 VLM 虚拟环境内的 Python 可执行文件路径。
func (s *Service) VLMPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.VLMVenvDir)
}

// EnsureASRVenv 使用优先探测到的 uv 创建或补装独立 asr-venv。
func (s *Service) EnsureASRVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if !s.asrInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "语音识别环境正在安装中，请等待当前任务完成后重试。", "asr-venv install already in progress")
	}
	defer s.asrInstallMu.Unlock()

	return s.ensureIsolatedMediaVenv(
		ctx,
		"安装语音识别环境（faster-whisper）",
		s.paths.ASRVenvDir,
		s.ASRPythonPath(),
		pypiMirror,
		BuildASRVenvCmds,
		onLog,
	)
}

// EnsureTTSVenv 使用优先探测到的 uv 创建或补装独立 tts-venv。
func (s *Service) EnsureTTSVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if !s.ttsInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "语音合成环境正在安装中，请等待当前任务完成后重试。", "tts-venv install already in progress")
	}
	defer s.ttsInstallMu.Unlock()

	return s.ensureIsolatedMediaVenv(
		ctx,
		"安装语音合成环境（Kokoro 中英文）",
		s.paths.TTSVenvDir,
		s.TTSPythonPath(),
		pypiMirror,
		BuildTTSVenvCmds,
		onLog,
	)
}

// EnsureVLMVenv 在 macOS 上使用优先探测到的 uv 创建或补装独立 vlm-venv（mlx-vlm）。
func (s *Service) EnsureVLMVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if s.effectiveGOOS() == "windows" {
		return errorsx.New(errorsx.CodeUnknown, "Windows 平台复用 PyTorch 环境运行识图模型，请在聊天页或环境设置中补装 pillow。", "vlm-venv is macOS only")
	}
	if !s.vlmInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "识图环境正在安装中，请等待当前任务完成后重试。", "vlm-venv install already in progress")
	}
	defer s.vlmInstallMu.Unlock()

	return s.ensureIsolatedMediaVenv(
		ctx,
		"安装识图模型环境（mlx-vlm）",
		s.paths.VLMVenvDir,
		s.VLMPythonPath(),
		pypiMirror,
		BuildVLMVenvCmds,
		onLog,
	)
}

// EnsureTorchPillow 在 Windows torch-venv 中按需补装 pillow（带 torch_constraints.txt 防覆盖 GPU 版 torch）。
func (s *Service) EnsureTorchPillow(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if !s.torchInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "PyTorch 运行环境正在安装或升级中，请等待当前任务完成后重试。", "torch-venv install already in progress")
	}
	defer s.torchInstallMu.Unlock()

	cfg, err := s.loadSettings()
	if err != nil {
		return err
	}
	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	if uvSource == UVSourceMissing || uvPath == "" {
		return errors.New("未找到可用的 uv 工具：请确认应用内置 uv 未被移除，或在「环境设置」中指定自定义 uv 路径。")
	}

	torchPython := s.TorchPythonPath()
	if !IsExecutableFileForOS(s.effectiveGOOS(), localTorchPythonPath(s.effectiveGOOS(), s.paths.TorchVenvDir)) {
		return errorsx.New(
			errorsx.CodeMissingDependency,
			"尚未安装 PyTorch 运行环境：请先在「环境设置」中一键安装运行环境后再补装 pillow。",
			"torch-venv python not found: "+torchPython,
		)
	}

	mirror := strings.TrimSpace(pypiMirror)
	if mirror == "" {
		mirror = cfg.PyPIMirror
	}
	cmds := BuildTorchPillowCmds(uvPath, s.paths.TorchVenvDir, mirror, cfg.PythonInstallMirror, os.Environ())

	logger := s.newTaskLogger("补装识图依赖 pillow（复用 PyTorch 环境）", onLog)
	defer logger.finish()

	runFn := s.runProcessFn
	if runFn == nil {
		runFn = task.RunProcess
	}

	constraintsPath := filepath.Join(s.paths.TorchVenvDir, torchConstraintsFileName)
	if !hasValidTorchConstraint(constraintsPath) {
		torchVersion, err := s.probeInstalledTorchVersion(ctx, runFn, torchPython, cmds[0].Env, logger)
		if err != nil {
			return err
		}
		if err := WriteTorchConstraintsFile(constraintsPath, torchVersion); err != nil {
			return err
		}
	}

	for _, spec := range cmds {
		if err := s.runLoggedSpec(ctx, runFn, spec, logger); err != nil {
			return err
		}
	}
	return nil
}

func (s *Service) ensureIsolatedMediaVenv(
	ctx context.Context,
	title, venvDir, pythonPath, pypiMirror string,
	buildCmds func(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec,
	onLog func(string),
) error {
	cfg, err := s.loadSettings()
	if err != nil {
		return err
	}
	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	if uvSource == UVSourceMissing || uvPath == "" {
		return errors.New("未找到可用的 uv 工具：请确认应用内置 uv 未被移除，或在「环境设置」中指定自定义 uv 路径。")
	}

	mirror := strings.TrimSpace(pypiMirror)
	if mirror == "" {
		mirror = cfg.PyPIMirror
	}
	cmds := buildCmds(uvPath, venvDir, mirror, cfg.PythonInstallMirror, os.Environ())
	if IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) && len(cmds) > 1 {
		cmds = cmds[1:]
	}
	return s.runProvisionTask(ctx, title, venvDir, cmds, onLog)
}

func (s *Service) probeASRVenv(ctx context.Context) (asrProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return asrProbePayload{}, false, err
	}
	pythonPath := s.ASRPythonPath()
	helperScript := filepath.Join(s.paths.ScriptsDir, "asr_helper.py")
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) || !isRegularFile(helperScript) {
		return asrProbePayload{}, false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, helperScript, "probe")
	HideCmdWindow(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return asrProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return asrProbePayload{}, false, probeCtx.Err()
		}
		return asrProbePayload{}, false, nil
	}

	var payload asrProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return asrProbePayload{}, false, nil
	}
	return payload, true, nil
}

func (s *Service) probeTTSVenv(ctx context.Context) (ttsProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return ttsProbePayload{}, false, err
	}
	pythonPath := s.TTSPythonPath()
	helperScript := filepath.Join(s.paths.ScriptsDir, "tts_helper.py")
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) || !isRegularFile(helperScript) {
		return ttsProbePayload{}, false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, helperScript, "probe")
	HideCmdWindow(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return ttsProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return ttsProbePayload{}, false, probeCtx.Err()
		}
		return ttsProbePayload{}, false, nil
	}

	var payload ttsProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return ttsProbePayload{}, false, nil
	}
	return payload, true, nil
}

func (s *Service) probeVLMVenv(ctx context.Context) (vlmProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return vlmProbePayload{}, false, err
	}
	pythonPath := s.VLMPythonPath()
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) {
		return vlmProbePayload{}, false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, "-c", vlmProbeScript)
	HideCmdWindow(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return vlmProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return vlmProbePayload{}, false, probeCtx.Err()
		}
		return vlmProbePayload{}, false, nil
	}

	var payload vlmProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return vlmProbePayload{}, false, nil
	}
	return payload, true, nil
}

func (s *Service) probeTorchPillow(ctx context.Context) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	pythonPath := s.TorchPythonPath()
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) {
		return false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, "-c", pillowProbeScript)
	HideCmdWindow(cmd)
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return false, probeCtx.Err()
		}
		return false, nil
	}
	return true, nil
}

func formatTTSPackages(p ttsProbePayload) string {
	var pkgs []string
	if p.Kokoro {
		pkgs = append(pkgs, "kokoro")
	}
	if p.Soundfile {
		pkgs = append(pkgs, "soundfile")
	}
	return strings.Join(pkgs, ", ")
}
