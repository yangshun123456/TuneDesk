package media

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	// KindASR 为轻任务类型标识：语音转文字。
	KindASR task.Kind = "asr"
	// KindTTS 为轻任务类型标识：文字转语音。
	KindTTS task.Kind = "tts"

	// EngineFasterWhisper / EngineQwen3ASR 为 ASR 引擎标识。
	EngineFasterWhisper = "faster-whisper"
	EngineQwen3ASR      = "qwen3-asr"
	// EngineKokoro / EngineQwen3TTS 为 TTS 引擎标识。
	EngineKokoro   = "kokoro"
	EngineQwen3TTS = "qwen3-tts"

	maxCapturedErrLines = 60
)

// ModelRef 描述由上层按 model_id 查表返回的本地语音模型元信息。
type ModelRef struct {
	ID           string
	RepoID       string
	LocalPath    string
	ModelType    string
	Format       string
	Capability   string
	TTSModelType string
}

// Service 管理独立隔离的本地 ASR / TTS 轻任务生命周期（各限 1 并发，不占重任务互斥锁）。
type Service struct {
	paths config.Paths
	env   *env.Service
	tasks *task.Manager

	// 测试注入钩子
	goos              string
	asrPythonFn       func() string
	ttsPythonFn       func() string
	mlxAudioPythonFn  func() string
	qwenAudioPythonFn func() string
	modelLookupFn     func(modelID string) (ModelRef, error)
	hfEnvFn           func() ([]string, error)
	runProcessFn      func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error

	mu        sync.Mutex
	asrCancel context.CancelFunc
	asrActive bool
	ttsCancel context.CancelFunc
	ttsActive bool
}

// SetModelLookup 注册按 model_id 查询 SQLite 模型记录的回调函数，避免信任前端传入的原始目录路径。
func (s *Service) SetModelLookup(fn func(modelID string) (ModelRef, error)) {
	s.mu.Lock()
	s.modelLookupFn = fn
	s.mu.Unlock()
}

// NewService 创建本地语音（ASR / TTS）服务实例。
func NewService(paths config.Paths, envSvc *env.Service, tasks *task.Manager) *Service {
	return &Service{
		paths:        paths,
		env:          envSvc,
		tasks:        tasks,
		runProcessFn: task.RunProcess,
	}
}

func (s *Service) asrPythonPath() string {
	if s.asrPythonFn != nil {
		return s.asrPythonFn()
	}
	if s.env == nil {
		return ""
	}
	return s.env.ASRPythonPath()
}

func (s *Service) ttsPythonPath() string {
	if s.ttsPythonFn != nil {
		return s.ttsPythonFn()
	}
	if s.env == nil {
		return ""
	}
	return s.env.TTSPythonPath()
}

func (s *Service) mlxAudioPythonPath() string {
	if s.mlxAudioPythonFn != nil {
		return s.mlxAudioPythonFn()
	}
	if s.env == nil {
		return ""
	}
	return s.env.MLXAudioPythonPath()
}

func (s *Service) qwenAudioPythonPath() string {
	if s.qwenAudioPythonFn != nil {
		return s.qwenAudioPythonFn()
	}
	if s.env == nil {
		return ""
	}
	return s.env.QwenAudioPythonPath()
}

func (s *Service) effectiveGOOS() string {
	if strings.TrimSpace(s.goos) != "" {
		return s.goos
	}
	return runtime.GOOS
}

func (s *Service) lookupModel(modelID string) (ModelRef, error) {
	id := strings.TrimSpace(modelID)
	if id == "" {
		return ModelRef{}, errorsx.New("invalid_model", "请选择本地模型库中的 Qwen 语音模型。", "empty model_id")
	}
	s.mu.Lock()
	fn := s.modelLookupFn
	s.mu.Unlock()
	if fn == nil {
		return ModelRef{}, errorsx.New("config_error", "模型查询服务尚未初始化，请重启应用后重试。", "modelLookupFn is nil")
	}
	ref, err := fn(id)
	if err != nil {
		return ModelRef{}, errorsx.New("model_not_found", "未找到指定的本地模型记录，请刷新模型库后重试。", err.Error())
	}
	return ref, nil
}

func (s *Service) resolveQwenAudioRuntime(ref ModelRef, capability string) (pythonPath, backend, helperScript string, err error) {
	// 先校验本地目录是否存在（目录缺失时 InspectModelCapability 会回退为 llm，若先查 capability 会误报「类别不匹配」）
	localPath := strings.TrimSpace(ref.LocalPath)
	info, statErr := os.Stat(localPath)
	if localPath == "" || statErr != nil || !info.IsDir() {
		return "", "", "", errorsx.New("model_not_found", "找不到对应的本地模型目录（可能已被移动或删除），请刷新模型库。", localPath)
	}
	if strings.ToLower(strings.TrimSpace(ref.Capability)) != capability {
		return "", "", "", errorsx.New(
			"unsupported_model_capability",
			fmt.Sprintf("所选模型类别不匹配：需要 %s 模型，当前为 %s。", strings.ToUpper(capability), strings.ToUpper(ref.Capability)),
			fmt.Sprintf("model=%s capability=%s want=%s", ref.ID, ref.Capability, capability),
		)
	}

	helperScript = filepath.Join(s.paths.ScriptsDir, "qwen_audio_helper.py")
	if !isRegularFile(helperScript) {
		return "", "", "", errorsx.New(
			errorsx.CodeMissingDependency,
			"未找到内置脚本 qwen_audio_helper.py，请重启应用后重试。",
			helperScript,
		)
	}

	goos := s.effectiveGOOS()
	format := strings.ToLower(strings.TrimSpace(ref.Format))
	if format == "mlx" {
		if goos == "windows" {
			return "", "", "", errorsx.New(
				"incompatible_model_format",
				"MLX 量化权重仅支持 macOS Apple Silicon；Windows 平台请下载官方 Qwen/Qwen3-ASR 或 Qwen/Qwen3-TTS 仓库。",
				fmt.Sprintf("model=%s format=mlx goos=windows", ref.ID),
			)
		}
		pyPath := s.mlxAudioPythonPath()
		if strings.TrimSpace(pyPath) == "" || (s.mlxAudioPythonFn == nil && !isRegularFile(pyPath)) {
			return "", "", "", errorsx.New(
				errorsx.CodeMissingDependency,
				"尚未安装 Qwen MLX 语音环境（mlx-audio-venv）：请点击「一键安装 mlx-audio-venv」。",
				"mlx-audio-venv python not found: "+pyPath,
			)
		}
		return pyPath, "mlx", helperScript, nil
	}

	pyPath := s.qwenAudioPythonPath()
	if strings.TrimSpace(pyPath) == "" || (s.qwenAudioPythonFn == nil && !isRegularFile(pyPath)) {
		msg := "尚未安装 Qwen 语音环境（qwen-audio-venv）：请先点击「一键安装 qwen-audio-venv」。"
		if goos != "windows" {
			msg = "尚未安装 Qwen 语音环境（qwen-audio-venv）：用于运行官方 HF 权重。建议安装该环境，或改下 mlx-community/* 版本搭配 mlx-audio-venv（Metal 速度更快）。"
		}
		return "", "", "", errorsx.New(errorsx.CodeMissingDependency, msg, "qwen-audio-venv python not found: "+pyPath)
	}
	return pyPath, "torch", helperScript, nil
}

func (s *Service) buildQwenOfflineEnv() []string {
	base := s.buildEnv()
	out := make([]string, 0, len(base)+1)
	for _, entry := range base {
		if strings.HasPrefix(entry, "HF_HUB_OFFLINE=") {
			continue
		}
		out = append(out, entry)
	}
	return append(out, "HF_HUB_OFFLINE=1")
}

func (s *Service) buildEnv() []string {
	if s.hfEnvFn != nil {
		if list, err := s.hfEnvFn(); err == nil {
			return list
		}
	}
	if s.env != nil {
		if list, err := s.env.HFEnv(); err == nil {
			return list
		}
	}
	return append([]string{}, os.Environ()...)
}

func (s *Service) runner() func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
	if s.runProcessFn != nil {
		return s.runProcessFn
	}
	return task.RunProcess
}

// StopAll 在应用关闭时取消所有活跃的 ASR / TTS 轻任务。
func (s *Service) StopAll() {
	s.StopASR()
	s.StopTTS()
}

func extractHelperError(lines []string, fallback string) string {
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
	raw := strings.TrimSpace(strings.Join(lines, "\n"))
	if raw == "" {
		raw = fallback
	}
	return errorsx.Translate(raw).UserMessage
}

func appendBounded(lines []string, line string) []string {
	lines = append(lines, line)
	if len(lines) > maxCapturedErrLines {
		return lines[len(lines)-maxCapturedErrLines:]
	}
	return lines
}

func isRegularFile(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
