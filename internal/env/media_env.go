package env

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	qwenAudioOverridesFileName = "overrides.txt"
	qwenAudioTransformersPin   = "transformers==4.57.6"
	qwenAudioMinDiskCUDAGiB    = 8.0
	qwenAudioMinDiskOtherGiB   = 4.0
)

var (
	asrCorePackages = []string{"faster-whisper"}
	// misaki[zh] 必须作为独立 argv 元素传给 uv pip install，禁止经由 shell 拼接。
	ttsCorePackages       = []string{"kokoro>=0.9.4", "misaki[zh]", "soundfile", "torch"}
	vlmCorePackages       = []string{"mlx-vlm", "pillow", "transformers"}
	mlxAudioCorePackages  = []string{"mlx-audio", "soundfile", "av"}
	qwenAudioCorePackages = []string{"qwen-asr", "qwen-tts", "av"}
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
	mlxAudioFallbackProbeScript = `import importlib.metadata as m, json
def ver(name):
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return ""
ma = ver("mlx-audio")
print(json.dumps({"event": "probe", "backend": "mlx", "mlx_audio": bool(ma), "mlx_audio_version": ma, "soundfile": bool(ver("soundfile")), "av": bool(ver("av"))}))
`
	qwenAudioFallbackProbeScript = `import importlib.metadata as m, json
def has(name):
    try:
        m.version(name)
        return True
    except m.PackageNotFoundError:
        return False
print(json.dumps({"event": "probe", "backend": "torch", "qwen_asr": has("qwen-asr"), "qwen_tts": has("qwen-tts"), "av": has("av")}))
`
	qwenTorchVersionProbeScript = `import importlib.metadata as m, json, torch
print(json.dumps({"torch": m.version("torch"), "torchaudio": m.version("torchaudio"), "cuda_available": bool(torch.cuda.is_available())}))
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

type mlxAudioProbePayload struct {
	Event           string `json:"event"`
	Backend         string `json:"backend"`
	MLXAudio        bool   `json:"mlx_audio"`
	MLXAudioVersion string `json:"mlx_audio_version"`
	Soundfile       bool   `json:"soundfile"`
	AV              bool   `json:"av"`
}

type qwenAudioProbePayload struct {
	Event   string `json:"event"`
	Backend string `json:"backend"`
	QwenASR bool   `json:"qwen_asr"`
	QwenTTS bool   `json:"qwen_tts"`
	AV      bool   `json:"av"`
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

// BuildMLXAudioVenvCmds 构造创建 macOS 独立 mlx-audio 虚拟环境（mlx-audio + soundfile + av）的 uv 命令序列。
func BuildMLXAudioVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	return buildIsolatedMediaVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror, mlxAudioCorePackages, baseEnv)
}

// BuildQwenAudioVenvCmds 构造独立 qwen-audio-venv 的两步安装命令序列：
// [0] 创建 venv；[1] 安装同源 torch + torchaudio（Windows CUDA 走 cu124/126/128，Windows CPU 走官方 cpu 索引，macOS 跟随 pypiMirror）；
// [2] 携带 -c torch_constraints.txt 与 --override overrides.txt 安装 qwen-asr、qwen-tts 与 av。
func BuildQwenAudioVenvCmds(goos, uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL string, baseEnv []string) []task.ProcessSpec {
	envVars := buildTorchUVEnv(baseEnv, pythonInstallMirror)
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS(goos, venvDir)
	constraintsPath := joinFilePathForVenv(venvDir, torchConstraintsFileName)
	overridesPath := joinFilePathForVenv(venvDir, qwenAudioOverridesFileName)

	torchArgs := []string{"pip", "install", "--python", pythonPath}
	prov := strings.ToLower(strings.TrimSpace(provider))
	if goos == "windows" {
		if prov != "cuda" {
			prov = "cpu"
		}
		if idxURL := ResolveTorchIndexURL(prov, cudaVersion, overrideIndexURL); idxURL != "" {
			torchArgs = append(torchArgs, "--index-url", idxURL)
		}
	} else if strings.TrimSpace(pypiMirror) == "tsinghua" {
		torchArgs = append(torchArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	torchArgs = append(torchArgs, "torch", "torchaudio")

	qwenArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		qwenArgs = append(qwenArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	qwenArgs = append(qwenArgs, "-c", constraintsPath, "--override", overridesPath)
	qwenArgs = append(qwenArgs, qwenAudioCorePackages...)

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: envVars},
		{Cmd: uvPath, Args: torchArgs, Env: envVars},
		{Cmd: uvPath, Args: qwenArgs, Env: envVars},
	}
}

// WriteQwenAudioOverridesFile 原子写出 overrides.txt 以统一 qwen-asr (==4.57.6) 与 qwen-tts (==4.57.3) 的 transformers 版本约束。
func WriteQwenAudioOverridesFile(path string) error {
	return writeFileAtomic(path, []byte(qwenAudioTransformersPin+"\n"), 0o644)
}

// WriteQwenTorchConstraintsFile 原子写出 torch_constraints.txt，同时锁定 torch 与 torchaudio 版本防止被后续 pip 安装覆盖。
func WriteQwenTorchConstraintsFile(path, torchVersion, torchaudioVersion string) error {
	tv := strings.TrimSpace(torchVersion)
	av := strings.TrimSpace(torchaudioVersion)
	if tv == "" || av == "" {
		return errors.New("torch and torchaudio versions must not be empty")
	}
	if strings.ContainsAny(tv, "\r\n\t ") || !reTorchVersion.MatchString(tv) {
		return fmt.Errorf("invalid torch version %q for constraints file", torchVersion)
	}
	if strings.ContainsAny(av, "\r\n\t ") || !reTorchVersion.MatchString(av) {
		return fmt.Errorf("invalid torchaudio version %q for constraints file", torchaudioVersion)
	}
	content := "torch==" + tv + "\ntorchaudio==" + av + "\n"
	return writeFileAtomic(path, []byte(content), 0o644)
}

func joinFilePathForVenv(venvDir, name string) string {
	if runtime.GOOS != "windows" && strings.Contains(venvDir, `\`) {
		trimmed := strings.TrimRight(strings.ReplaceAll(strings.TrimSpace(venvDir), "/", `\`), `\`)
		if trimmed == "" {
			return name
		}
		return trimmed + `\` + name
	}
	return filepath.Join(venvDir, name)
}

func computeQwenAudioMismatch(goos, installedProvider string, gpus []GPUInfo) bool {
	if goos != "windows" {
		return false
	}
	inst := strings.ToLower(strings.TrimSpace(installedProvider))
	if inst == "" {
		return false
	}
	hasNvidia := hasNvidiaGPU(gpus)
	if hasNvidia && inst != "cuda" {
		return true
	}
	if !hasNvidia && inst == "cuda" {
		return true
	}
	return false
}

func hasNvidiaGPU(gpus []GPUInfo) bool {
	for _, g := range gpus {
		if strings.EqualFold(strings.TrimSpace(g.Vendor), "nvidia") {
			return true
		}
	}
	return false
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

// MLXAudioPythonPath 返回独立 mlx-audio 虚拟环境内的 Python 可执行文件路径。
func (s *Service) MLXAudioPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.MLXAudioVenvDir)
}

// QwenAudioPythonPath 返回独立 qwen-audio 虚拟环境内的 Python 可执行文件路径。
func (s *Service) QwenAudioPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.QwenAudioVenvDir)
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

// EnsureMLXAudioVenv 在 macOS 上使用 uv 创建或补装独立 mlx-audio-venv（mlx-audio + soundfile + av）。
func (s *Service) EnsureMLXAudioVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if s.effectiveGOOS() == "windows" {
		return errorsx.New(errorsx.CodeUnknown, "MLX 语音环境（mlx-audio-venv）仅支持 macOS Apple Silicon，Windows 平台请安装 qwen-audio-venv。", "mlx-audio-venv is macOS only")
	}
	if !s.mlxAudioInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "Qwen MLX 语音环境正在安装中，请等待当前任务完成后重试。", "mlx-audio-venv install already in progress")
	}
	defer s.mlxAudioInstallMu.Unlock()

	return s.ensureIsolatedMediaVenv(
		ctx,
		"安装 Qwen MLX 语音环境（mlx-audio）",
		s.paths.MLXAudioVenvDir,
		s.MLXAudioPythonPath(),
		pypiMirror,
		BuildMLXAudioVenvCmds,
		onLog,
	)
}

// EnsureQwenAudioVenv 创建或重装独立 qwen-audio-venv（qwen-asr + qwen-tts + av）。
// Windows 检测到 NVIDIA GPU 时按两步法安装 CUDA 版 torch + torchaudio，否则安装 CPU 版；
// 无论 python 是否已存在，都会重跑 Step 1 以确保切换 CPU/CUDA 时替换正确的 torch wheel。
func (s *Service) EnsureQwenAudioVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if !s.qwenAudioInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "Qwen 语音环境正在安装中，请等待当前任务完成后重试。", "qwen-audio-venv install already in progress")
	}
	defer s.qwenAudioInstallMu.Unlock()

	cfg, err := s.loadSettings()
	if err != nil {
		return err
	}
	goos := s.effectiveGOOS()

	targetProvider := "cpu"
	cudaVersion := ""
	if goos == "windows" {
		var gpus []GPUInfo
		if s.detectGPUsFn != nil {
			gpus = s.detectGPUsFn(ctx)
		}
		for _, g := range gpus {
			if strings.EqualFold(strings.TrimSpace(g.Vendor), "nvidia") {
				targetProvider = "cuda"
				cudaVersion = strings.TrimSpace(g.CUDAVersion)
				break
			}
		}
	} else {
		targetProvider = "mps"
	}

	minDiskGiB := qwenAudioMinDiskOtherGiB
	if targetProvider == "cuda" {
		minDiskGiB = qwenAudioMinDiskCUDAGiB
	}
	snap, err := s.readSysmonFn(existingAncestor(s.paths.QwenAudioVenvDir))
	if err != nil {
		return fmt.Errorf("检查磁盘空间失败: %w", err)
	}
	freeDiskGB := float64(snap.FreeDiskBytes) / gibBytes
	if freeDiskGB < minDiskGiB {
		return errorsx.New(
			"insufficient_disk_space",
			fmt.Sprintf("磁盘空间不足：安装 Qwen 语音环境（%s）至少需要 %.0f GiB 可用空间，当前仅剩 %.2f GiB。请清理磁盘后重试。", targetProvider, minDiskGiB, freeDiskGB),
			fmt.Sprintf("free=%.2fGiB required=%.2fGiB provider=%s", freeDiskGB, minDiskGiB, targetProvider),
		)
	}

	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	if uvSource == UVSourceMissing || uvPath == "" {
		return errors.New("未找到可用的 uv 工具：请确认应用内置 uv 未被移除，或在「环境设置」中指定自定义 uv 路径。")
	}

	mirror := strings.TrimSpace(pypiMirror)
	if mirror == "" {
		mirror = cfg.PyPIMirror
	}
	cmds := BuildQwenAudioVenvCmds(goos, uvPath, s.paths.QwenAudioVenvDir, targetProvider, cudaVersion, mirror, cfg.PythonInstallMirror, cfg.PyTorchIndexURL, os.Environ())

	prevState, hasState := readProviderState(s.paths.QwenAudioVenvDir)
	providerSwitched := hasState && prevState.Provider != "" && prevState.Provider != targetProvider
	pythonExists := IsExecutableFileForOS(goos, localTorchPythonPath(goos, s.paths.QwenAudioVenvDir))
	if providerSwitched {
		if err := removeTorchVenvDir(s.paths.QwenAudioVenvDir); err != nil {
			return fmt.Errorf("清理旧版 qwen-audio-venv 失败: %w", err)
		}
		pythonExists = false
	}

	if err := os.MkdirAll(filepath.Dir(s.paths.QwenAudioVenvDir), 0o755); err != nil {
		return fmt.Errorf("create venv parent dir %q: %w", filepath.Dir(s.paths.QwenAudioVenvDir), err)
	}

	logger := s.newTaskLogger(fmt.Sprintf("安装 Qwen 语音环境（qwen-asr / qwen-tts · %s）", targetProvider), onLog)
	defer logger.finish()

	if providerSwitched {
		logger.emit("stdout", fmt.Sprintf("检测到 Qwen 语音后端变更（%s -> %s），已清理旧环境并干净重建匹配的 torch 与 torchaudio wheel。", prevState.Provider, targetProvider))
	}

	runFn := s.runProcessFn
	if runFn == nil {
		runFn = task.RunProcess
	}

	step0Venv, step1Torch, step2Qwen := cmds[0], cmds[1], cmds[2]
	if !pythonExists {
		if err := s.runLoggedSpec(ctx, runFn, step0Venv, logger); err != nil {
			return err
		}
	}
	if err := s.runLoggedSpec(ctx, runFn, step1Torch, logger); err != nil {
		return err
	}

	qwenPython := localTorchPythonPath(goos, s.paths.QwenAudioVenvDir)
	torchVer, torchaudioVer, cudaAvail, err := s.probeInstalledQwenTorchVersions(ctx, runFn, qwenPython, step1Torch.Env, logger)
	if err != nil {
		return err
	}
	constraintsPath := filepath.Join(s.paths.QwenAudioVenvDir, torchConstraintsFileName)
	if err := WriteQwenTorchConstraintsFile(constraintsPath, torchVer, torchaudioVer); err != nil {
		return fmt.Errorf("写入 %s 失败: %w", torchConstraintsFileName, err)
	}
	overridesPath := filepath.Join(s.paths.QwenAudioVenvDir, qwenAudioOverridesFileName)
	if err := WriteQwenAudioOverridesFile(overridesPath); err != nil {
		return fmt.Errorf("写入 %s 失败: %w", qwenAudioOverridesFileName, err)
	}
	logger.emit("stdout", fmt.Sprintf("已锁定 torch==%s、torchaudio==%s 与 %s。", torchVer, torchaudioVer, qwenAudioTransformersPin))

	if err := s.runLoggedSpec(ctx, runFn, step2Qwen, logger); err != nil {
		return err
	}

	if goos == "windows" && targetProvider == "cuda" && !cudaAvail {
		logger.emit("stderr", "告警：已安装 CUDA 版 PyTorch，但当前探测到 torch.cuda.is_available() 为 False，运行时将自动回退 CPU，请检查 NVIDIA 驱动版本。")
	}
	if err := writeQwenProviderState(s.paths.QwenAudioVenvDir, targetProvider, torchVer, cudaAvail); err != nil {
		return fmt.Errorf("写入 %s 失败: %w", providerStateFileName, err)
	}
	logger.emit("stdout", fmt.Sprintf("Qwen 语音环境就绪：provider=%s, torch=%s, torchaudio=%s, cuda_available=%v", targetProvider, torchVer, torchaudioVer, cudaAvail))
	return nil
}

func writeQwenProviderState(venvDir, provider, torchVersion string, cudaAvail bool) error {
	ts, err := json.Marshal(time.Now().Unix())
	if err != nil {
		return err
	}
	ca := cudaAvail
	st := providerState{
		Provider:      strings.ToLower(strings.TrimSpace(provider)),
		TorchVersion:  strings.TrimSpace(torchVersion),
		CUDAAvailable: &ca,
		InstalledAt:   ts,
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return writeFileAtomic(filepath.Join(venvDir, providerStateFileName), data, 0o644)
}

func (s *Service) probeInstalledQwenTorchVersions(
	ctx context.Context,
	runFn func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error,
	pythonPath string,
	envVars []string,
	logger *taskLogger,
) (torchVer, torchaudioVer string, cudaAvail bool, err error) {
	spec := task.ProcessSpec{
		Cmd:  pythonPath,
		Args: []string{"-c", qwenTorchVersionProbeScript},
		Env:  envVars,
	}
	var lastLine string
	runErr := runFn(ctx, spec, func(stream, line string) {
		trimmed := strings.TrimSpace(line)
		if stream == "stdout" && strings.HasPrefix(trimmed, "{") {
			lastLine = trimmed
		}
		if logger != nil {
			logger.emit(stream, line)
		}
	})
	if runErr != nil {
		return "", "", false, fmt.Errorf("探测 qwen-audio-venv 中的 torch/torchaudio 版本失败: %w", runErr)
	}
	var payload struct {
		Torch         string `json:"torch"`
		Torchaudio    string `json:"torchaudio"`
		CUDA          bool   `json:"cuda_available"`
	}
	if err := json.Unmarshal([]byte(lastLine), &payload); err != nil || strings.TrimSpace(payload.Torch) == "" || strings.TrimSpace(payload.Torchaudio) == "" {
		return "", "", false, fmt.Errorf("解析 qwen-audio-venv torch/torchaudio 版本失败: %q", lastLine)
	}
	return strings.TrimSpace(payload.Torch), strings.TrimSpace(payload.Torchaudio), payload.CUDA, nil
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

func (s *Service) probeMLXAudioVenv(ctx context.Context) (mlxAudioProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return mlxAudioProbePayload{}, false, err
	}
	pythonPath := s.MLXAudioPythonPath()
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) {
		return mlxAudioProbePayload{}, false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	helperScript := filepath.Join(s.paths.ScriptsDir, "qwen_audio_helper.py")
	var cmd *exec.Cmd
	if isRegularFile(helperScript) {
		cmd = exec.CommandContext(probeCtx, pythonPath, helperScript, "probe", "--backend=mlx")
	} else {
		cmd = exec.CommandContext(probeCtx, pythonPath, "-c", mlxAudioFallbackProbeScript)
	}
	HideCmdWindow(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return mlxAudioProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return mlxAudioProbePayload{}, false, probeCtx.Err()
		}
		return mlxAudioProbePayload{}, false, nil
	}

	var payload mlxAudioProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return mlxAudioProbePayload{}, false, nil
	}
	return payload, true, nil
}

func (s *Service) probeQwenAudioVenv(ctx context.Context) (qwenAudioProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return qwenAudioProbePayload{}, false, err
	}
	pythonPath := s.QwenAudioPythonPath()
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) {
		return qwenAudioProbePayload{}, false, nil
	}
	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	helperScript := filepath.Join(s.paths.ScriptsDir, "qwen_audio_helper.py")
	var cmd *exec.Cmd
	if isRegularFile(helperScript) {
		cmd = exec.CommandContext(probeCtx, pythonPath, helperScript, "probe", "--backend=torch")
	} else {
		cmd = exec.CommandContext(probeCtx, pythonPath, "-c", qwenAudioFallbackProbeScript)
	}
	HideCmdWindow(cmd)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return qwenAudioProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return qwenAudioProbePayload{}, false, probeCtx.Err()
		}
		return qwenAudioProbePayload{}, false, nil
	}

	var payload qwenAudioProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return qwenAudioProbePayload{}, false, nil
	}
	return payload, true, nil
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

func formatQwenAudioPackages(p qwenAudioProbePayload) string {
	var pkgs []string
	if p.QwenASR {
		pkgs = append(pkgs, "qwen-asr")
	}
	if p.QwenTTS {
		pkgs = append(pkgs, "qwen-tts")
	}
	if p.AV {
		pkgs = append(pkgs, "av")
	}
	return strings.Join(pkgs, ", ")
}
