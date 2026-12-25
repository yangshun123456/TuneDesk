package media

import (
	"context"
	"encoding/json"
	"os"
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

	maxCapturedErrLines = 60
)

// Service 管理独立隔离的本地 ASR / TTS 轻任务生命周期（各限 1 并发，不占重任务互斥锁）。
type Service struct {
	paths config.Paths
	env   *env.Service
	tasks *task.Manager

	// 测试注入钩子
	asrPythonFn  func() string
	ttsPythonFn  func() string
	hfEnvFn      func() ([]string, error)
	runProcessFn func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error

	mu        sync.Mutex
	asrCancel context.CancelFunc
	asrActive bool
	ttsCancel context.CancelFunc
	ttsActive bool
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
