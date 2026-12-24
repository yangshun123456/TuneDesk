package env

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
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
)

// ResolveBundledUV 检查 <App>.app/Contents/MacOS/<exe> 同级 ../Resources/bin/uv 是否存在且可执行。
func ResolveBundledUV(exePath string) string {
	if strings.TrimSpace(exePath) == "" {
		return ""
	}
	candidate := filepath.Clean(filepath.Join(filepath.Dir(exePath), "..", "Resources", "bin", "uv"))
	if isExecutableFile(candidate) {
		return candidate
	}
	return ""
}

// BuildMLXVenvCmds 构造创建 MLX 独立虚拟环境并安装核心依赖的 uv 命令序列。
func BuildMLXVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, upgrade bool, baseEnv []string) []task.ProcessSpec {
	env := buildUVEnv(baseEnv, pythonInstallMirror)
	venvArgs := []string{"venv", "--python", defaultPythonVersion, venvDir}

	pythonPath := filepath.Join(venvDir, "bin", "python")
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

	pythonPath := filepath.Join(venvDir, "bin", "python")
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

// EnsureGGUFVenv 使用优先探测到的 uv 创建独立 GGUF 转换虚拟环境，不会触碰 mlx-venv。
func (s *Service) EnsureGGUFVenv(ctx context.Context, pypiMirror string, convertScriptPath string, onLog func(string)) error {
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
		_, scriptPath = FindLlamaCPP(cfg.CustomLlamaCPPDir, os.Getenv("PATH"), s.brewPrefixes)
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

func (s *Service) runProvisionTask(ctx context.Context, title, venvDir string, cmds []task.ProcessSpec, onLog func(string)) error {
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
			appErr := errorsx.Translate(raw)
			emitLine("stderr", appErr.UserMessage)
			return appErr
		}
	}
	return nil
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
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	return info.Mode().IsRegular() && info.Mode().Perm()&0o111 != 0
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
