package env

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	// TorchIndexCUDA124 为 PyTorch CUDA 12.4 官方 wheel 索引源。
	TorchIndexCUDA124 = "https://download.pytorch.org/whl/cu124"
	// TorchIndexCUDA126 为 PyTorch CUDA 12.6 官方 wheel 索引源。
	TorchIndexCUDA126 = "https://download.pytorch.org/whl/cu126"
	// TorchIndexCUDA128 为 PyTorch CUDA 12.8 官方 wheel 索引源。
	TorchIndexCUDA128 = "https://download.pytorch.org/whl/cu128"
	// TorchIndexXPU 为 PyTorch Intel XPU 官方 wheel 索引源。
	TorchIndexXPU = "https://download.pytorch.org/whl/xpu"
	// TorchIndexROCmWinDefault 为 AMD 官方 Windows ROCm 默认 wheel 索引源（可通过 Settings.PyTorchIndexURL 覆盖）。
	TorchIndexROCmWinDefault = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
	// TorchIndexCPU 为 PyTorch CPU 官方 wheel 索引源。
	TorchIndexCPU = "https://download.pytorch.org/whl/cpu"

	// PinnedLlamaCPPCommit 为 llama.cpp 上游参考标签（与 PinnedGGUFVersion 同步）；
	// 发布打包前应核验并将引用固定为不可变的 40 位 commit SHA，同时填入下方 defaultConvertScriptSHA256。
	PinnedLlamaCPPCommit = "gguf-v0.19.0"
	// PinnedGGUFVersion 固定 PyPI gguf 包版本，与 convert_hf_to_gguf.py 来源标签一致。
	PinnedGGUFVersion = "0.19.0"
	// ConvertHFToGGUFURL 为固定标签的 convert_hf_to_gguf.py 下载地址。
	ConvertHFToGGUFURL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/" + PinnedLlamaCPPCommit + "/convert_hf_to_gguf.py"
	// defaultConvertScriptSHA256 默认留空（仅在显式配置校验值时 fail-closed）；
	// 发布打包阶段应核验上游文件后将其固定为 40 位 commit SHA 对应的真实 SHA-256。
	defaultConvertScriptSHA256 = ""

	torchConstraintsFileName  = "torch_constraints.txt"
	providerStateFileName     = "provider_state.json"
	convertHFToGGUFFileName   = "convert_hf_to_gguf.py"
	// 先 import torch 以暴露 DLL 缺失等加载问题，再读取分发包元数据版本（而非 torch.__version__），
	// 避免 PyPI/清华源安装的 torch wheel 元数据为 2.4.1 而 torch.__version__ 为 2.4.1+cpu 时导致 uv 解析失败。
	torchVersionProbeScript   = "import torch; import importlib.metadata; print(importlib.metadata.version('torch'))"
	maxConvertScriptSizeBytes = 16 * 1024 * 1024
	convertDownloadTimeout    = 60 * time.Second
)

var (
	torchHFCorePackages = []string{
		"transformers",
		"peft",
		"trl",
		"datasets",
		"accelerate",
		"pyyaml",
		"huggingface_hub",
		"safetensors",
		"tqdm",
	}
	reCUDAVersionMajorMinor = regexp.MustCompile(`^\s*(\d+)(?:\.(\d+))?`)
	reTorchVersion          = regexp.MustCompile(`^\d+\.\d+(?:\.\d+)?[a-zA-Z0-9._+\-]*$`)
)

// ResolveTorchIndexURL 按 Provider 与 CUDA 版本解析 PyTorch 专用 wheel 索引源；overrideURL 非空时无条件优先。
// directml 默认托管在标准 PyPI（返回空字符串，未覆写时由上层根据用户 PyPI 镜像决定是否走清华源）。
func ResolveTorchIndexURL(provider, cudaVersion, overrideURL string) string {
	if override := strings.TrimSpace(overrideURL); override != "" {
		return override
	}
	switch strings.ToLower(strings.TrimSpace(provider)) {
	case "cuda":
		major, minor, ok := parseCUDAMajorMinor(cudaVersion)
		if !ok {
			return TorchIndexCUDA124
		}
		if major > 12 || (major == 12 && minor >= 8) {
			return TorchIndexCUDA128
		}
		if major == 12 && minor >= 6 {
			return TorchIndexCUDA126
		}
		return TorchIndexCUDA124
	case "xpu":
		return TorchIndexXPU
	case "rocm":
		return TorchIndexROCmWinDefault
	case "directml":
		return ""
	default:
		return TorchIndexCPU
	}
}

// BuildTorchVenvCmds 构造 Windows PyTorch 两步安装命令序列：
// [0] 创建虚拟环境；[1] 安装 torch/torch-directml（CUDA/XPU/ROCm/CPU 强制走专用源防覆盖，DirectML 未覆写时跟随清华 PyPI 镜像）；
// [2] 带 -c torch_constraints.txt 安装 HF 生态依赖（尊重用户 pypiMirror 设置）。
func BuildTorchVenvCmds(uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL string, baseEnv []string) ([]task.ProcessSpec, error) {
	constraintsPath := joinTorchConstraintsPath(venvDir)
	return buildTorchVenvCmds(uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL, constraintsPath, false, baseEnv)
}

func buildTorchVenvCmds(
	uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL, constraintsPath string,
	upgrade bool,
	baseEnv []string,
) ([]task.ProcessSpec, error) {
	prov, err := normalizeTorchProvider(provider)
	if err != nil {
		return nil, err
	}

	env := buildTorchUVEnv(baseEnv, pythonInstallMirror)
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS("windows", venvDir)
	torchPkg := "torch"
	if prov == "directml" {
		torchPkg = "torch-directml"
	}
	torchArgs := []string{"pip", "install", "--python", pythonPath}
	if upgrade {
		torchArgs = append(torchArgs, "--upgrade")
	}
	if indexURL := ResolveTorchIndexURL(prov, cudaVersion, overrideIndexURL); indexURL != "" {
		torchArgs = append(torchArgs, "--index-url", indexURL)
	} else if prov == "directml" && strings.TrimSpace(pypiMirror) == "tsinghua" {
		torchArgs = append(torchArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	torchArgs = append(torchArgs, torchPkg)

	hfArgs := []string{"pip", "install", "--python", pythonPath}
	if upgrade {
		hfArgs = append(hfArgs, "--upgrade")
	}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		hfArgs = append(hfArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	hfArgs = append(hfArgs, "-c", constraintsPath)
	hfArgs = append(hfArgs, torchHFCorePackages...)
	if prov == "cuda" {
		hfArgs = append(hfArgs, "bitsandbytes")
	}

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: env},
		{Cmd: uvPath, Args: torchArgs, Env: env},
		{Cmd: uvPath, Args: hfArgs, Env: env},
	}, nil
}

// BuildTorchGGUFDepsCmds 构造复用 torch-venv 安装固定版本 gguf 转换依赖的 uv 命令序列，
// 通过 -c torch_constraints.txt 防止 GPU 版 torch 被降级或覆盖。
func BuildTorchGGUFDepsCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	env := buildTorchUVEnv(baseEnv, pythonInstallMirror)
	pythonPath := VenvPythonPathForOS("windows", venvDir)
	constraintsPath := joinTorchConstraintsPath(venvDir)

	installArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	installArgs = append(installArgs, "-c", constraintsPath, "gguf=="+PinnedGGUFVersion, "sentencepiece", "protobuf", "numpy")

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

// WriteTorchConstraintsFile 将精确的 torch==<version> 原子写入约束文件，防止后续 pip 安装覆盖 GPU wheel。
func WriteTorchConstraintsFile(constraintsPath, torchVersion string) error {
	trimmed := strings.TrimSpace(torchVersion)
	if trimmed == "" {
		return errors.New("torch version must not be empty")
	}
	if strings.ContainsAny(trimmed, "\r\n\t ") || !reTorchVersion.MatchString(trimmed) {
		return fmt.Errorf("invalid torch version %q for constraints file", torchVersion)
	}
	content := "torch==" + trimmed + "\n"
	return writeFileAtomic(constraintsPath, []byte(content), 0o644)
}

// EnsureTorchVenv 在 Windows 上按两步安装并校验 PyTorch 运行环境：
// 磁盘空间预检 -> 切换后端时重建虚拟环境 -> 安装 torch -> 探测并锁定 torch_constraints.txt -> 安装 HF 生态 -> 写入 provider_state.json。
func (s *Service) EnsureTorchVenv(ctx context.Context, provider, pypiMirror string, upgrade bool, onLog func(string)) error {
	if !s.torchInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "PyTorch 运行环境正在安装或升级中，请等待当前任务完成后重试。", "torch-venv install already in progress")
	}
	defer s.torchInstallMu.Unlock()

	cfg, err := s.loadSettings()
	if err != nil {
		return err
	}

	var (
		selectedGPU  *GPUInfo
		autoProvider string
		gpus         []GPUInfo
	)
	effectivePref := strings.TrimSpace(provider)
	if effectivePref == "" {
		effectivePref = cfg.PreferredProvider
	}
	if s.detectGPUsFn != nil {
		gpus = s.detectGPUsFn(ctx)
		selectedGPU, autoProvider = SelectGPUAndProvider(gpus, effectivePref, cfg.PreferredGPUIndex)
	}

	rawProvider := strings.TrimSpace(provider)
	if rawProvider == "" {
		rawProvider = autoProvider
	}
	if rawProvider == "" {
		rawProvider = "cpu"
	}
	targetProvider, err := normalizeTorchProvider(rawProvider)
	if err != nil {
		return err
	}

	cudaVersion := ""
	if targetProvider == "cuda" {
		if selectedGPU != nil && selectedGPU.CUDAVersion != "" {
			cudaVersion = selectedGPU.CUDAVersion
		} else {
			for _, g := range gpus {
				if g.Vendor == "nvidia" && g.CUDAVersion != "" {
					cudaVersion = g.CUDAVersion
					break
				}
			}
		}
	}

	// 磁盘空间预检必须先于清理旧环境和调用 runProcessFn。
	caps := BuildCapabilities("windows", targetProvider, cfg.ExperimentalQLoRA, selectedGPU)
	snap, err := s.readSysmonFn(existingAncestor(s.paths.TorchVenvDir))
	if err != nil {
		return fmt.Errorf("检查磁盘空间失败: %w", err)
	}
	freeDiskGB := float64(snap.FreeDiskBytes) / gibBytes
	if freeDiskGB < caps.RequiredFreeDiskGB {
		return errorsx.New(
			"insufficient_disk_space",
			fmt.Sprintf("磁盘空间不足：安装 %s 运行环境至少需要 %.0f GiB 可用空间，当前仅剩 %.2f GiB。请清理磁盘空间后重试。", targetProvider, caps.RequiredFreeDiskGB, freeDiskGB),
			fmt.Sprintf("free=%.2fGiB required=%.2fGiB provider=%s", freeDiskGB, caps.RequiredFreeDiskGB, targetProvider),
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

	constraintsPath := filepath.Join(s.paths.TorchVenvDir, torchConstraintsFileName)
	cmds, err := buildTorchVenvCmds(uvPath, s.paths.TorchVenvDir, targetProvider, cudaVersion, mirror, cfg.PythonInstallMirror, cfg.PyTorchIndexURL, constraintsPath, upgrade, os.Environ())
	if err != nil {
		return err
	}

	prevState, hasState := readProviderState(s.paths.TorchVenvDir)
	providerSwitched := hasState && prevState.Provider != "" && prevState.Provider != targetProvider

	torchPython := s.TorchPythonPath()
	pythonExists := IsExecutableFileForOS(s.effectiveGOOS(), localTorchPythonPath(s.effectiveGOOS(), s.paths.TorchVenvDir))
	if providerSwitched {
		if err := removeTorchVenvDir(s.paths.TorchVenvDir); err != nil {
			return fmt.Errorf("清理旧版 torch-venv 失败: %w", err)
		}
		pythonExists = false
	}

	if err := os.MkdirAll(filepath.Dir(s.paths.TorchVenvDir), 0o755); err != nil {
		return fmt.Errorf("create venv parent dir %q: %w", filepath.Dir(s.paths.TorchVenvDir), err)
	}

	logger := s.newTaskLogger("安装 / 升级 PyTorch 运行环境", onLog)
	defer logger.finish()

	if providerSwitched {
		logger.emit("stdout", fmt.Sprintf("检测到运行时后端变更（%s -> %s），已清理旧环境并准备干净重建。", prevState.Provider, targetProvider))
	}

	runFn := s.runProcessFn
	if runFn == nil {
		runFn = task.RunProcess
	}

	step0Venv, step1Torch, step2HF := cmds[0], cmds[1], cmds[2]
	if !pythonExists {
		if err := s.runLoggedSpec(ctx, runFn, step0Venv, logger); err != nil {
			return err
		}
	}
	if err := s.runLoggedSpec(ctx, runFn, step1Torch, logger); err != nil {
		return err
	}

	torchVersion, err := s.probeInstalledTorchVersion(ctx, runFn, torchPython, step1Torch.Env, logger)
	if err != nil {
		return err
	}
	if err := WriteTorchConstraintsFile(constraintsPath, torchVersion); err != nil {
		return fmt.Errorf("写入 %s 失败: %w", torchConstraintsFileName, err)
	}
	logger.emit("stdout", fmt.Sprintf("已锁定 PyTorch 版本约束：torch==%s (%s)", torchVersion, constraintsPath))

	if err := s.runLoggedSpec(ctx, runFn, step2HF, logger); err != nil {
		return err
	}

	if err := writeProviderState(s.paths.TorchVenvDir, targetProvider, torchVersion); err != nil {
		return fmt.Errorf("写入 %s 失败: %w", providerStateFileName, err)
	}
	logger.emit("stdout", fmt.Sprintf("PyTorch 运行环境就绪：provider=%s, torch=%s", targetProvider, torchVersion))
	return nil
}

func (s *Service) ensureWindowsGGUFDeps(ctx context.Context, pypiMirror, convertScriptPath string, onLog func(string)) error {
	if !s.ggufInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "GGUF 转换环境正在安装中，请等待当前任务完成后重试。", "gguf-venv install already in progress")
	}
	defer s.ggufInstallMu.Unlock()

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
			"尚未安装 PyTorch 运行环境：Windows 端 GGUF 转换复用 torch-venv，请先在「环境设置」中一键安装运行环境。",
			"torch-venv python not found: "+torchPython,
		)
	}

	mirror := strings.TrimSpace(pypiMirror)
	if mirror == "" {
		mirror = cfg.PyPIMirror
	}
	cmds := BuildTorchGGUFDepsCmds(uvPath, s.paths.TorchVenvDir, mirror, cfg.PythonInstallMirror, os.Environ())

	logger := s.newTaskLogger("安装 GGUF 转换依赖（复用 PyTorch 环境）", onLog)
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
			return fmt.Errorf("写入 %s 失败: %w", torchConstraintsFileName, err)
		}
		logger.emit("stdout", fmt.Sprintf("已补充生成 PyTorch 版本约束：torch==%s", torchVersion))
	}

	for _, spec := range cmds {
		if err := s.runLoggedSpec(ctx, runFn, spec, logger); err != nil {
			return err
		}
	}

	scriptPath := strings.TrimSpace(convertScriptPath)
	if scriptPath == "" {
		scriptPath = FindLlamaCPPForOS(s.effectiveGOOS(), cfg.CustomLlamaCPPDir, s.paths.GGUFToolsDir, os.Getenv("PATH"), s.brewPrefixes).ConvertScriptPath
	}
	if scriptPath == "" {
		if _, err := s.downloadConvertHFToGGUF(ctx, logger.emit); err != nil {
			return err
		}
	}
	return nil
}

// DownloadConvertHFToGGUF 下载固定标签版本的 convert_hf_to_gguf.py 到 paths.GGUFToolsDir，
// 进行非空/可选 SHA-256 校验并以原子方式落盘，失败时不会残留半成品或临时文件。
func (s *Service) DownloadConvertHFToGGUF(ctx context.Context, onLog func(string)) (string, error) {
	emit := func(stream, line string) {
		if s.tasks == nil {
			s.appendFallbackLog(fmt.Sprintf("[%s] %s", stream, line))
		}
		if onLog != nil {
			onLog(line)
		}
	}
	return s.downloadConvertHFToGGUF(ctx, emit)
}

func (s *Service) downloadConvertHFToGGUF(ctx context.Context, emit func(stream, line string)) (string, error) {
	downloadURL := strings.TrimSpace(s.convertScriptURL)
	if downloadURL == "" {
		downloadURL = ConvertHFToGGUFURL
	}
	logLine := func(stream, line string) {
		if emit != nil {
			emit(stream, line)
		}
	}

	logLine("stdout", fmt.Sprintf("正在下载 convert_hf_to_gguf.py（来源：%s）...", downloadURL))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, downloadURL, nil)
	if err != nil {
		err = fmt.Errorf("创建下载请求失败: %w", err)
		logLine("stderr", err.Error())
		return "", err
	}
	client := &http.Client{Timeout: convertDownloadTimeout}
	resp, err := client.Do(req)
	if err != nil {
		wrapped := formatConvertDownloadError(downloadURL, err)
		logLine("stderr", wrapped.Error())
		return "", wrapped
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		err = fmt.Errorf("下载 convert_hf_to_gguf.py 失败：HTTP %d %s", resp.StatusCode, resp.Status)
		logLine("stderr", err.Error())
		return "", err
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxConvertScriptSizeBytes+1))
	if err != nil {
		wrapped := formatConvertDownloadError(downloadURL, err)
		logLine("stderr", wrapped.Error())
		return "", wrapped
	}
	if len(data) > maxConvertScriptSizeBytes {
		err = fmt.Errorf("convert_hf_to_gguf.py 文件超过大小上限（%d MiB），已拒绝写入", maxConvertScriptSizeBytes/(1024*1024))
		logLine("stderr", err.Error())
		return "", err
	}

	expectedSHA := strings.TrimSpace(s.convertScriptSHA256)
	if expectedSHA == "" {
		expectedSHA = defaultConvertScriptSHA256
	}
	shaHex, err := validateDownloadedScript(data, expectedSHA)
	if err != nil {
		logLine("stderr", err.Error())
		return "", err
	}

	if referencesGGUFPy(data) {
		logLine("stdout", fmt.Sprintf("提示：该脚本包含 gguf-py 路径引用；运行时将优先使用已安装的 PyPI gguf==%s。", PinnedGGUFVersion))
	}

	targetPath := filepath.Join(s.paths.GGUFToolsDir, convertHFToGGUFFileName)
	if err := writeFileAtomic(targetPath, data, 0o644); err != nil {
		err = fmt.Errorf("原子写入 convert_hf_to_gguf.py 失败: %w", err)
		logLine("stderr", err.Error())
		return "", err
	}
	logLine("stdout", fmt.Sprintf("已下载 convert_hf_to_gguf.py：%s（SHA-256: %s）", targetPath, shaHex))
	return targetPath, nil
}

func formatConvertDownloadError(downloadURL string, err error) error {
	if errors.Is(err, context.Canceled) {
		return err
	}
	raw := err.Error()
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errorsx.TranslateForOS("windows", raw).Code == errorsx.CodeNetworkTimeout {
		return errorsx.New(
			errorsx.CodeNetworkTimeout,
			fmt.Sprintf("下载 convert_hf_to_gguf.py 失败（网络超时或连接重置）：国内网络访问 GitHub 可能受限，请手动下载 convert_hf_to_gguf.py（来源：%s）放入本地目录，并在「环境设置」中配置 custom_llama_cpp_dir（本地 llama.cpp 目录）后重试。", downloadURL),
			raw,
		)
	}
	return fmt.Errorf("下载 convert_hf_to_gguf.py 失败: %w", err)
}

func hasValidTorchConstraint(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 {
		return false
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "torch==") {
			continue
		}
		ver := strings.TrimSpace(strings.TrimPrefix(trimmed, "torch=="))
		if ver != "" && reTorchVersion.MatchString(ver) {
			return true
		}
	}
	return false
}

type taskLogger struct {
	svc       *Service
	taskID    string
	onLog     func(string)
	mu        sync.Mutex
	captured  []string
	finished  bool
}

func (s *Service) newTaskLogger(title string, onLog func(string)) *taskLogger {
	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(task.KindEnvInstall, title)
		s.trackTaskID(taskID)
	}
	return &taskLogger{
		svc:    s,
		taskID: taskID,
		onLog:  onLog,
	}
}

func (l *taskLogger) emit(stream, line string) {
	l.mu.Lock()
	l.captured = append(l.captured, line)
	if len(l.captured) > maxCapturedErrLines {
		l.captured = l.captured[len(l.captured)-maxCapturedErrLines:]
	}
	l.mu.Unlock()

	if l.svc.tasks != nil {
		l.svc.tasks.AppendLog(l.taskID, stream, line)
	} else {
		l.svc.appendFallbackLog(fmt.Sprintf("[%s] %s", stream, line))
	}
	if l.onLog != nil {
		l.onLog(line)
	}
}

func (l *taskLogger) resetCaptured() {
	l.mu.Lock()
	l.captured = nil
	l.mu.Unlock()
}

func (l *taskLogger) capturedText() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return strings.Join(l.captured, "\n")
}

func (l *taskLogger) finish() {
	l.mu.Lock()
	if l.finished {
		l.mu.Unlock()
		return
	}
	l.finished = true
	l.mu.Unlock()
	if l.svc.tasks != nil && l.taskID != "" {
		l.svc.tasks.FinishLight(l.taskID)
	}
}

func (s *Service) runLoggedSpec(
	ctx context.Context,
	runFn func(context.Context, task.ProcessSpec, func(string, string)) error,
	spec task.ProcessSpec,
	logger *taskLogger,
) error {
	logger.resetCaptured()
	logger.emit("stdout", fmt.Sprintf("执行: %s %s", spec.Cmd, strings.Join(spec.Args, " ")))
	if err := runFn(ctx, spec, logger.emit); err != nil {
		if errors.Is(err, context.Canceled) {
			logger.emit("stderr", "任务已取消。")
			return err
		}
		raw := logger.capturedText()
		if raw != "" {
			raw = raw + "\n" + err.Error()
		} else {
			raw = err.Error()
		}
		appErr := errorsx.TranslateForOS(s.effectiveGOOS(), raw)
		logger.emit("stderr", appErr.UserMessage)
		return appErr
	}
	return nil
}

func (s *Service) probeInstalledTorchVersion(
	ctx context.Context,
	runFn func(context.Context, task.ProcessSpec, func(string, string)) error,
	torchPython string,
	env []string,
	logger *taskLogger,
) (string, error) {
	if s.probeTorchVenvFn != nil {
		payload, ok, err := s.probeTorchVenvFn(ctx)
		if err != nil {
			return "", err
		}
		ver := strings.TrimSpace(payload.TorchVersion)
		if !ok || ver == "" || !reTorchVersion.MatchString(ver) {
			return "", errorsx.New(
				errorsx.CodeMissingDependency,
				"无法探测已安装的 PyTorch 版本，已中止后续依赖安装以防止 GPU 版本被覆盖。",
				fmt.Sprintf("probeTorchVenvFn returned ok=%v torch_version=%q", ok, payload.TorchVersion),
			)
		}
		return ver, nil
	}

	probeSpec := task.ProcessSpec{
		Cmd:  torchPython,
		Args: []string{"-c", torchVersionProbeScript},
		Env:  env,
	}
	logger.resetCaptured()
	logger.emit("stdout", fmt.Sprintf("执行: %s -c %q", torchPython, torchVersionProbeScript))

	var (
		mu      sync.Mutex
		version string
	)
	err := runFn(ctx, probeSpec, func(stream, line string) {
		logger.emit(stream, line)
		if stream != "stdout" {
			return
		}
		trimmed := strings.TrimSpace(line)
		if reTorchVersion.MatchString(trimmed) {
			mu.Lock()
			version = trimmed
			mu.Unlock()
		}
	})
	if err != nil {
		if errors.Is(err, context.Canceled) {
			logger.emit("stderr", "任务已取消。")
			return "", err
		}
		raw := logger.capturedText()
		if raw != "" {
			raw = raw + "\n" + err.Error()
		} else {
			raw = err.Error()
		}
		appErr := errorsx.TranslateForOS(s.effectiveGOOS(), raw)
		logger.emit("stderr", appErr.UserMessage)
		return "", appErr
	}

	mu.Lock()
	ver := version
	mu.Unlock()
	if ver == "" {
		return "", errorsx.New(
			errorsx.CodeMissingDependency,
			"无法读取已安装的 PyTorch 版本号，已中止后续依赖安装以防止 GPU 版本被覆盖。",
			"torch version probe returned empty output",
		)
	}
	return ver, nil
}

func normalizeTorchProvider(provider string) (string, error) {
	prov := strings.ToLower(strings.TrimSpace(provider))
	switch prov {
	case "cuda", "xpu", "rocm", "directml", "cpu":
		return prov, nil
	default:
		return "", fmt.Errorf("不支持的 PyTorch provider %q：仅支持 cuda / xpu / rocm / directml / cpu", provider)
	}
}

func parseCUDAMajorMinor(version string) (major, minor int, ok bool) {
	m := reCUDAVersionMajorMinor.FindStringSubmatch(version)
	if len(m) < 2 {
		return 0, 0, false
	}
	maj, err := strconv.Atoi(m[1])
	if err != nil {
		return 0, 0, false
	}
	min := 0
	if len(m) >= 3 && m[2] != "" {
		parsedMin, err := strconv.Atoi(m[2])
		if err != nil {
			return 0, 0, false
		}
		min = parsedMin
	}
	return maj, min, true
}

func buildTorchUVEnv(baseEnv []string, pythonInstallMirror string) []string {
	return upsertEnv(buildUVEnv(baseEnv, pythonInstallMirror), map[string]string{
		"NO_COLOR": "1",
	})
}

func joinTorchConstraintsPath(venvDir string) string {
	if runtime.GOOS != "windows" && strings.Contains(venvDir, `\`) {
		trimmed := strings.TrimRight(strings.ReplaceAll(strings.TrimSpace(venvDir), "/", `\`), `\`)
		if trimmed == "" {
			return torchConstraintsFileName
		}
		return trimmed + `\` + torchConstraintsFileName
	}
	return filepath.Join(venvDir, torchConstraintsFileName)
}

func localTorchPythonPath(goos, venvDir string) string {
	if goos == "windows" {
		return filepath.Join(venvDir, "Scripts", "python.exe")
	}
	return filepath.Join(venvDir, "bin", "python")
}

func removeTorchVenvDir(venvDir string) error {
	trimmed := strings.TrimSpace(venvDir)
	if trimmed == "" || trimmed == "." || trimmed == "/" || trimmed == `\` {
		return fmt.Errorf("refusing to remove unsafe torch-venv dir %q", venvDir)
	}
	cleaned := filepath.Clean(trimmed)
	if cleaned == filepath.Dir(cleaned) || isWindowsDriveRoot(cleaned) {
		return fmt.Errorf("refusing to remove unsafe root torch-venv dir %q", venvDir)
	}
	return os.RemoveAll(cleaned)
}

func isWindowsDriveRoot(p string) bool {
	if len(p) < 2 || len(p) > 3 {
		return false
	}
	drive := p[0]
	isLetter := (drive >= 'a' && drive <= 'z') || (drive >= 'A' && drive <= 'Z')
	if !isLetter || p[1] != ':' {
		return false
	}
	return len(p) == 2 || p[2] == '\\' || p[2] == '/'
}

func writeProviderState(torchVenvDir, provider, torchVersion string) error {
	ts, err := json.Marshal(time.Now().Unix())
	if err != nil {
		return err
	}
	st := providerState{
		Provider:     strings.ToLower(strings.TrimSpace(provider)),
		TorchVersion: strings.TrimSpace(torchVersion),
		InstalledAt:  ts,
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return writeFileAtomic(filepath.Join(torchVenvDir, providerStateFileName), data, 0o644)
}

func validateDownloadedScript(data []byte, expectedSHA256 string) (string, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return "", errors.New("下载的 convert_hf_to_gguf.py 内容为空，已拒绝写入")
	}
	lowerPrefix := strings.ToLower(string(trimmed[:min(len(trimmed), 128)]))
	if strings.HasPrefix(lowerPrefix, "<!doctype html") || strings.HasPrefix(lowerPrefix, "<html") {
		return "", errors.New("下载的 convert_hf_to_gguf.py 返回了 HTML 页面而非 Python 脚本，已拒绝写入")
	}
	sum := sha256.Sum256(data)
	actualHex := hex.EncodeToString(sum[:])
	if want := strings.ToLower(strings.TrimSpace(expectedSHA256)); want != "" && actualHex != want {
		return "", fmt.Errorf("convert_hf_to_gguf.py SHA-256 校验失败：期望 %s，实际 %s", want, actualHex)
	}
	return actualHex, nil
}

func referencesGGUFPy(data []byte) bool {
	lower := bytes.ToLower(data)
	return bytes.Contains(lower, []byte("gguf-py")) || bytes.Contains(lower, []byte("gguf_py"))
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
