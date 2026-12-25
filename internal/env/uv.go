package env

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	// TsinghuaPyPIIndexURL 为清华 PyPI 镜像地址。
	TsinghuaPyPIIndexURL = "https://pypi.tuna.tsinghua.edu.cn/simple"

	defaultPythonVersion = "3.12"
	maxCapturedErrLines  = 80
)

var (
	mlxCorePackages = []string{"mlx-lm[train]", "huggingface_hub", "transformers", "pyyaml"}
	ggufFallbackPkg = []string{"gguf", "torch", "sentencepiece", "transformers", "protobuf", "numpy", "safetensors"}
	kbCorePackages  = []string{"fastembed", "pypdf", "python-docx"}
)

// VenvPythonPathForOS 按目标操作系统返回虚拟环境内的 Python 解释器路径（Unix: bin/python，Windows: Scripts\python.exe）。
func VenvPythonPathForOS(goos, venvDir string) string {
	if goos == "windows" {
		if runtime.GOOS == "windows" {
			return filepath.Join(venvDir, "Scripts", "python.exe")
		}
		trimmed := strings.TrimRight(strings.ReplaceAll(strings.TrimSpace(venvDir), "/", `\`), `\`)
		if trimmed == "" {
			return `Scripts\python.exe`
		}
		return trimmed + `\Scripts\python.exe`
	}
	if goos == runtime.GOOS {
		return filepath.Join(venvDir, "bin", "python")
	}
	return path.Join(strings.ReplaceAll(venvDir, `\`, "/"), "bin", "python")
}

// IsExecutableFileForOS 按目标操作系统判断路径是否为可执行普通文件。
// Windows 忽略 POSIX +x 位，仅校验普通文件且扩展名为 .exe/.cmd/.bat/.com（不区分大小写）。
func IsExecutableFileForOS(goos, filePath string) bool {
	if strings.TrimSpace(filePath) == "" {
		return false
	}
	info, err := os.Stat(filePath)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	if goos == "windows" {
		switch strings.ToLower(filepath.Ext(filePath)) {
		case ".exe", ".cmd", ".bat", ".com":
			return true
		default:
			return false
		}
	}
	return info.Mode().Perm()&0o111 != 0
}

// ResolveBundledUV 检查当前平台内置 uv 是否存在且可执行。
func ResolveBundledUV(exePath string) string {
	return ResolveBundledUVForOS(runtime.GOOS, exePath)
}

// ResolveBundledUVForOS 按目标操作系统探测随应用打包的 uv 可执行文件。
// Darwin: <exeDir>/../Resources/bin/uv；Windows: <exeDir>/resources/bin/uv.exe 或 <exeDir>/uv.exe。
func ResolveBundledUVForOS(goos, exePath string) string {
	if strings.TrimSpace(exePath) == "" {
		return ""
	}
	exeDir := filepath.Dir(exePath)
	if goos == "windows" {
		candidates := []string{
			filepath.Clean(filepath.Join(exeDir, "resources", "bin", "uv.exe")),
			filepath.Clean(filepath.Join(exeDir, "uv.exe")),
		}
		for _, cand := range candidates {
			if IsExecutableFileForOS("windows", cand) {
				return cand
			}
		}
		return ""
	}
	candidate := filepath.Clean(filepath.Join(exeDir, "..", "Resources", "bin", "uv"))
	if IsExecutableFileForOS(goos, candidate) {
		return candidate
	}
	return ""
}

// BuildMLXVenvCmds 构造创建 MLX 独立虚拟环境并安装核心依赖的 uv 命令序列。
func BuildMLXVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, upgrade bool, baseEnv []string) []task.ProcessSpec {
	env := buildUVEnv(baseEnv, pythonInstallMirror)
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS(runtime.GOOS, venvDir)
	installArgs := []string{"pip", "install", "--python", pythonPath}
	if upgrade {
		installArgs = append(installArgs, "--upgrade")
	}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	installArgs = append(installArgs, mlxCorePackages...)

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: env},
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

// BuildGGUFVenvCmds 构造创建独立 GGUF 转换虚拟环境并安装转换依赖的 uv 命令序列。
func BuildGGUFVenvCmds(uvPath, venvDir, convertScriptPath, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	env := buildUVEnv(baseEnv, pythonInstallMirror)
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS(runtime.GOOS, venvDir)
	installArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}

	if reqFile := findGGUFRequirementsFile(convertScriptPath); reqFile != "" {
		installArgs = append(installArgs, "-r", reqFile)
	} else {
		installArgs = append(installArgs, ggufFallbackPkg...)
	}

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: env},
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

// BuildKBVenvCmds 构造创建独立知识库轻量虚拟环境（无 PyTorch）并安装解析与向量依赖的 uv 命令序列。
func BuildKBVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec {
	env := upsertEnv(buildUVEnv(baseEnv, pythonInstallMirror), map[string]string{
		"NO_COLOR": "1",
	})
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := VenvPythonPathForOS(runtime.GOOS, venvDir)
	installArgs := []string{"pip", "install", "--python", pythonPath}
	if strings.TrimSpace(pypiMirror) == "tsinghua" {
		installArgs = append(installArgs, "--index-url", TsinghuaPyPIIndexURL)
	}
	installArgs = append(installArgs, kbCorePackages...)

	return []task.ProcessSpec{
		{Cmd: uvPath, Args: venvArgs, Env: env},
		{Cmd: uvPath, Args: installArgs, Env: env},
	}
}

// EnsureMLXVenv 使用优先探测到的 uv 创建或升级 MLX 独立虚拟环境。
func (s *Service) EnsureMLXVenv(ctx context.Context, pypiMirror string, upgrade bool, onLog func(string)) error {
	if !s.mlxInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "MLX 环境正在安装或升级中，请等待当前任务完成后重试。", "mlx-venv install already in progress")
	}
	defer s.mlxInstallMu.Unlock()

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
	cmds := BuildMLXVenvCmds(uvPath, s.paths.MLXVenvDir, mirror, cfg.PythonInstallMirror, upgrade, os.Environ())
	if isExecutableFile(s.MLXPythonPath()) && len(cmds) > 1 {
		cmds = cmds[1:]
	}
	return s.runProvisionTask(ctx, "安装 / 升级 MLX 运行环境", s.paths.MLXVenvDir, cmds, onLog)
}

// EnsureRuntimeVenv 按当前目标平台路由至主力运行时虚拟环境安装逻辑（darwin -> mlx-venv，windows -> torch-venv）。
func (s *Service) EnsureRuntimeVenv(ctx context.Context, pypiMirror string, upgrade bool, onLog func(string)) error {
	if s.effectiveGOOS() == "windows" {
		return s.EnsureTorchVenv(ctx, "", pypiMirror, upgrade, onLog)
	}
	return s.EnsureMLXVenv(ctx, pypiMirror, upgrade, onLog)
}

// EnsureGGUFVenv 使用优先探测到的 uv 创建独立 GGUF 转换虚拟环境，不会触碰 mlx-venv。
// Windows 平台下复用 torch-venv 安装锁定版本的 GGUF 依赖并下载固定提交的 convert_hf_to_gguf.py。
func (s *Service) EnsureGGUFVenv(ctx context.Context, pypiMirror string, convertScriptPath string, onLog func(string)) error {
	if s.effectiveGOOS() == "windows" {
		return s.ensureWindowsGGUFDeps(ctx, pypiMirror, convertScriptPath, onLog)
	}
	if !s.ggufInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "GGUF 转换环境正在安装中，请等待当前任务完成后重试。", "gguf-venv install already in progress")
	}
	defer s.ggufInstallMu.Unlock()

	cfg, err := s.loadSettings()
	if err != nil {
		return err
	}
	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	if uvSource == UVSourceMissing || uvPath == "" {
		return errors.New("未找到可用的 uv 工具：请确认应用内置 uv 未被移除，或在「环境设置」中指定自定义 uv 路径。")
	}

	scriptPath := strings.TrimSpace(convertScriptPath)
	if scriptPath == "" {
		scriptPath = FindLlamaCPPForOS(s.effectiveGOOS(), cfg.CustomLlamaCPPDir, s.paths.GGUFToolsDir, os.Getenv("PATH"), s.brewPrefixes).ConvertScriptPath
	}
	mirror := strings.TrimSpace(pypiMirror)
	if mirror == "" {
		mirror = cfg.PyPIMirror
	}
	cmds := BuildGGUFVenvCmds(uvPath, s.paths.GGUFVenvDir, scriptPath, mirror, cfg.PythonInstallMirror, os.Environ())
	if isExecutableFile(s.GGUFPythonPath()) && len(cmds) > 1 {
		cmds = cmds[1:]
	}
	return s.runProvisionTask(ctx, "安装 GGUF 转换环境", s.paths.GGUFVenvDir, cmds, onLog)
}

// EnsureKBVenv 使用优先探测到的 uv 创建独立知识库轻量虚拟环境，不会触碰 mlx-venv 或 gguf-venv。
func (s *Service) EnsureKBVenv(ctx context.Context, pypiMirror string, onLog func(string)) error {
	if !s.kbInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "知识库组件正在安装或下载中，请等待当前任务完成后重试。", "kb-venv install or model download already in progress")
	}
	defer s.kbInstallMu.Unlock()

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
	cmds := BuildKBVenvCmds(uvPath, s.paths.KBVenvDir, mirror, cfg.PythonInstallMirror, os.Environ())
	if isExecutableFile(s.KBPythonPath()) && len(cmds) > 1 {
		cmds = cmds[1:]
	}
	return s.runProvisionTask(ctx, "安装知识库组件（PDF/DOCX 与语义向量）", s.paths.KBVenvDir, cmds, onLog)
}

// DownloadKBModel 使用 kb-venv 下载并校验默认语义向量模型，尊重全局 HF_ENDPOINT 与 HF_TOKEN。
func (s *Service) DownloadKBModel(ctx context.Context, onLog func(string)) error {
	if !s.kbInstallMu.TryLock() {
		return errorsx.New("env_install_busy", "知识库组件正在安装或下载中，请等待当前任务完成后重试。", "kb-venv install or model download already in progress")
	}
	defer s.kbInstallMu.Unlock()

	kbPython := s.KBPythonPath()
	if !isExecutableFile(kbPython) {
		return errorsx.New(
			errorsx.CodeMissingDependency,
			"知识库组件尚未安装：请先点击「一键安装知识库组件」后再下载语义向量模型。",
			"kb-venv python not found: "+kbPython,
		)
	}
	helperScript := filepath.Join(s.paths.ScriptsDir, "kb_helper.py")
	if !isRegularFile(helperScript) {
		return errorsx.New(
			errorsx.CodeMissingDependency,
			"未找到知识库辅助脚本 kb_helper.py，请重启应用以同步内置脚本。",
			"kb_helper.py not found: "+helperScript,
		)
	}
	if err := os.MkdirAll(s.paths.KBModelsDir, 0o755); err != nil {
		return fmt.Errorf("create kb models dir %q: %w", s.paths.KBModelsDir, err)
	}

	hfEnv, err := s.HFEnv()
	if err != nil {
		return err
	}
	cmdEnv := upsertEnv(hfEnv, map[string]string{
		"FASTEMBED_CACHE_PATH":  s.paths.KBModelsDir,
		"TOKENIZERS_PARALLELISM": "false",
	})
	spec := task.ProcessSpec{
		Cmd: kbPython,
		Args: []string{
			helperScript,
			"download-model",
			"--model=" + DefaultKBEmbedModel,
			"--cache-dir=" + s.paths.KBModelsDir,
		},
		Env: cmdEnv,
	}
	return s.runProvisionTaskWithTranslator(ctx, "下载知识库语义向量模型", s.paths.KBModelsDir, []task.ProcessSpec{spec}, onLog, translateKBHelperError)
}

func (s *Service) runProvisionTask(ctx context.Context, title, venvDir string, cmds []task.ProcessSpec, onLog func(string)) error {
	return s.runProvisionTaskWithTranslator(ctx, title, venvDir, cmds, onLog, errorsx.Translate)
}

func (s *Service) runProvisionTaskWithTranslator(
	ctx context.Context,
	title, venvDir string,
	cmds []task.ProcessSpec,
	onLog func(string),
	translateFn func(raw string) errorsx.AppError,
) error {
	if err := os.MkdirAll(filepath.Dir(venvDir), 0o755); err != nil {
		return fmt.Errorf("create venv parent dir %q: %w", filepath.Dir(venvDir), err)
	}

	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(task.KindEnvInstall, title)
		s.trackTaskID(taskID)
		defer s.tasks.FinishLight(taskID)
	}

	var (
		captureMu sync.Mutex
		captured  []string
	)
	emitLine := func(stream, line string) {
		captureMu.Lock()
		captured = append(captured, line)
		if len(captured) > maxCapturedErrLines {
			captured = captured[len(captured)-maxCapturedErrLines:]
		}
		captureMu.Unlock()

		if s.tasks != nil {
			s.tasks.AppendLog(taskID, stream, line)
		} else {
			s.appendFallbackLog(fmt.Sprintf("[%s] %s", stream, line))
		}
		if onLog != nil {
			onLog(line)
		}
	}

	runFn := s.runProcessFn
	if runFn == nil {
		runFn = task.RunProcess
	}

	for _, spec := range cmds {
		emitLine("stdout", fmt.Sprintf("执行: %s %s", spec.Cmd, strings.Join(spec.Args, " ")))
		if err := runFn(ctx, spec, emitLine); err != nil {
			if errors.Is(err, context.Canceled) {
				emitLine("stderr", "任务已取消。")
				return err
			}
			captureMu.Lock()
			raw := strings.Join(captured, "\n")
			captureMu.Unlock()
			if raw != "" {
				raw = raw + "\n" + err.Error()
			} else {
				raw = err.Error()
			}
			appErr := translateFn(raw)
			emitLine("stderr", appErr.UserMessage)
			return appErr
		}
	}
	return nil
}

func translateKBHelperError(raw string) errorsx.AppError {
	appErr := errorsx.Translate(raw)
	if appErr.Code != errorsx.CodeUnknown {
		return appErr
	}
	if msg := extractKBHelperErrorMessage(raw); msg != "" {
		return errorsx.New(errorsx.CodeUnknown, msg, raw)
	}
	return appErr
}

func extractKBHelperErrorMessage(raw string) string {
	lines := strings.Split(raw, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var payload struct {
			Event   string `json:"event"`
			Message string `json:"message"`
		}
		if err := json.Unmarshal([]byte(line), &payload); err == nil && payload.Event == "error" {
			if msg := strings.TrimSpace(payload.Message); msg != "" {
				return msg
			}
		}
	}
	return ""
}

func findGGUFRequirementsFile(convertScriptPath string) string {
	trimmed := strings.TrimSpace(convertScriptPath)
	if trimmed == "" {
		return ""
	}
	dir := filepath.Dir(trimmed)
	candidates := []string{
		filepath.Join(dir, "requirements", "requirements-convert_hf_to_gguf.txt"),
		filepath.Join(dir, "requirements-convert_hf_to_gguf.txt"),
		filepath.Join(dir, "..", "requirements", "requirements-convert_hf_to_gguf.txt"),
	}
	for _, cand := range candidates {
		cleaned := filepath.Clean(cand)
		if isRegularFile(cleaned) {
			return cleaned
		}
	}
	return ""
}

func buildUVEnv(baseEnv []string, pythonInstallMirror string) []string {
	var env []string
	if baseEnv == nil {
		env = os.Environ()
	} else {
		env = baseEnv
	}
	mirror := strings.TrimSpace(pythonInstallMirror)
	if mirror == "" {
		out := make([]string, len(env))
		copy(out, env)
		return out
	}
	return upsertEnv(env, map[string]string{
		"UV_PYTHON_INSTALL_MIRROR": mirror,
	})
}

func upsertEnv(base []string, updates map[string]string) []string {
	out := make([]string, 0, len(base)+len(updates))
	for _, entry := range base {
		key, _, found := strings.Cut(entry, "=")
		if found {
			if _, override := updates[key]; override {
				continue
			}
		}
		out = append(out, entry)
	}
	for key, val := range updates {
		out = append(out, key+"="+val)
	}
	return out
}

func isExecutableFile(path string) bool {
	return IsExecutableFileForOS(runtime.GOOS, path)
}

func isRegularFile(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	return info.Mode().IsRegular()
}
