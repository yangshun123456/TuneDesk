package media

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const maxAudioFileBytes = 500 * 1024 * 1024

var allowedAudioExts = map[string]bool{
	".wav":  true,
	".mp3":  true,
	".m4a":  true,
	".flac": true,
	".ogg":  true,
	".webm": true,
}

// ASRRequest 描述一次本地音频转写请求。
type ASRRequest struct {
	AudioPath string `json:"audio_path"`
	Model     string `json:"model"`
	Language  string `json:"language"`
	Device    string `json:"device"`
	Engine    string `json:"engine,omitempty"`
	ModelID   string `json:"model_id,omitempty"`
}

// ASRSegment 描述单条带起止时间戳（秒）的识别分段。
type ASRSegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// ASREvent 描述实时推送给前端的转写进度、告警、草稿与分段事件。
type ASREvent struct {
	Event         string  `json:"event"`
	Message       string  `json:"message,omitempty"`
	Start         float64 `json:"start,omitempty"`
	End           float64 `json:"end,omitempty"`
	Text          string  `json:"text,omitempty"`
	Language      string  `json:"language,omitempty"`
	DeviceUsed    string  `json:"device_used,omitempty"`
	IsFinal       bool    `json:"is_final,omitempty"`
	HasTimestamps bool    `json:"has_timestamps,omitempty"`
}

// ASRResult 描述一次转写完成后的汇总结果。
type ASRResult struct {
	Text          string       `json:"text"`
	Language      string       `json:"language"`
	DurationSec   float64      `json:"duration_sec"`
	DeviceUsed    string       `json:"device_used"`
	HasTimestamps bool         `json:"has_timestamps"`
	Segments      []ASRSegment `json:"segments"`
	SRT           string       `json:"srt"`
}

// Transcribe 执行本地 ASR 音频转写并通过 onEvent 推送流式分段（同时最多 1 个任务）。
func (s *Service) Transcribe(ctx context.Context, req ASRRequest, onEvent func(ASREvent)) (ASRResult, error) {
	audioPath := strings.TrimSpace(req.AudioPath)
	if audioPath == "" {
		return ASRResult{}, errorsx.New("invalid_audio", "请选择要转写的音频文件。", "empty audio_path")
	}
	info, err := os.Stat(audioPath)
	if err != nil || !info.Mode().IsRegular() {
		return ASRResult{}, errorsx.New("invalid_audio", "找不到指定的音频文件，请重新选择。", audioPath)
	}
	ext := strings.ToLower(filepath.Ext(audioPath))
	if !allowedAudioExts[ext] {
		return ASRResult{}, errorsx.New("invalid_audio", "不支持的音频格式：仅支持 wav / mp3 / m4a / flac / ogg / webm。", ext)
	}
	if info.Size() <= 0 {
		return ASRResult{}, errorsx.New("invalid_audio", "音频文件为空，无法转写。", audioPath)
	}
	if info.Size() > maxAudioFileBytes {
		return ASRResult{}, errorsx.New("invalid_audio", "音频文件超过 500 MiB 上限，请分段后再试。", fmt.Sprintf("size=%d", info.Size()))
	}

	engine := strings.ToLower(strings.TrimSpace(req.Engine))
	if engine == "" {
		engine = EngineFasterWhisper
	}

	var (
		spec      task.ProcessSpec
		taskTitle string
		isQwen    bool
	)
	switch engine {
	case EngineFasterWhisper:
		pythonPath := s.asrPythonPath()
		if strings.TrimSpace(pythonPath) == "" || (s.asrPythonFn == nil && !isRegularFile(pythonPath)) {
			return ASRResult{}, errorsx.New(
				errorsx.CodeMissingDependency,
				"语音识别环境尚未安装：请先点击「一键安装语音识别环境」。",
				"asr-venv python not found: "+pythonPath,
			)
		}
		helperScript := filepath.Join(s.paths.ScriptsDir, "asr_helper.py")
		if !isRegularFile(helperScript) {
			return ASRResult{}, errorsx.New(
				errorsx.CodeMissingDependency,
				"未找到内置脚本 asr_helper.py，请重启应用后重试。",
				helperScript,
			)
		}

		model := strings.TrimSpace(req.Model)
		if model == "" {
			model = "small"
		}
		language := strings.TrimSpace(req.Language)
		if language == "" {
			language = "auto"
		}
		device := strings.TrimSpace(req.Device)
		if device == "" {
			device = "cpu"
		}
		if err := os.MkdirAll(s.paths.ASRModelsDir, 0o755); err != nil {
			return ASRResult{}, fmt.Errorf("create asr models dir: %w", err)
		}
		taskTitle = "本地语音转文字 (" + filepath.Base(audioPath) + ")"
		spec = task.ProcessSpec{
			Cmd: pythonPath,
			Args: []string{
				helperScript,
				"transcribe",
				"--audio=" + audioPath,
				"--model=" + model,
				"--language=" + language,
				"--device=" + device,
				"--cache-dir=" + s.paths.ASRModelsDir,
			},
			Env: s.buildEnv(),
		}

	case EngineQwen3ASR:
		ref, err := s.lookupModel(req.ModelID)
		if err != nil {
			return ASRResult{}, err
		}
		pythonPath, backend, helperScript, err := s.resolveQwenAudioRuntime(ref, "asr")
		if err != nil {
			return ASRResult{}, err
		}
		language := strings.TrimSpace(req.Language)
		if language == "" {
			language = "auto"
		}
		device := strings.TrimSpace(req.Device)
		if device == "" {
			device = "auto"
		}
		isQwen = true
		taskTitle = "Qwen3-ASR 转写 (" + filepath.Base(audioPath) + ")"
		spec = task.ProcessSpec{
			Cmd: pythonPath,
			Args: []string{
				helperScript,
				"asr",
				"--backend=" + backend,
				"--model-dir=" + ref.LocalPath,
				"--audio=" + audioPath,
				"--language=" + language,
				"--device=" + device,
			},
			Env: s.buildQwenOfflineEnv(),
		}

	default:
		return ASRResult{}, errorsx.New("invalid_asr_engine", "不支持的语音识别引擎："+engine, engine)
	}

	s.mu.Lock()
	if s.asrActive {
		s.mu.Unlock()
		return ASRResult{}, errorsx.New("asr_busy", "当前已有音频正在转写中，请等待完成或先点击停止。", "asr already running")
	}
	runCtx, cancel := context.WithCancel(ctx)
	s.asrActive = true
	s.asrCancel = cancel
	s.mu.Unlock()

	defer func() {
		cancel()
		s.mu.Lock()
		s.asrActive = false
		s.asrCancel = nil
		s.mu.Unlock()
	}()

	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(KindASR, taskTitle)
		defer s.tasks.FinishLight(taskID)
	}

	var (
		mu       sync.Mutex
		lines    []string
		segments []ASRSegment
		result   ASRResult
		gotDone  bool
	)

	err = s.runner()(runCtx, spec, func(stream, line string) {
		if s.tasks != nil && taskID != "" {
			s.tasks.AppendLog(taskID, stream, line)
		}
		trimmed := strings.TrimSpace(line)
		mu.Lock()
		lines = appendBounded(lines, trimmed)
		mu.Unlock()

		if stream != "stdout" || !strings.HasPrefix(trimmed, "{") {
			return
		}
		var raw map[string]any
		if uerr := json.Unmarshal([]byte(trimmed), &raw); uerr != nil {
			return
		}
		evName, _ := raw["event"].(string)
		switch evName {
		case "progress", "warning":
			msg, _ := raw["message"].(string)
			if onEvent != nil {
				onEvent(ASREvent{Event: evName, Message: msg})
			}
		case "segment":
			var seg ASRSegment
			if uerr := json.Unmarshal([]byte(trimmed), &seg); uerr == nil {
				mu.Lock()
				segments = append(segments, seg)
				mu.Unlock()
				if onEvent != nil {
					onEvent(ASREvent{
						Event: "segment",
						Start: seg.Start,
						End:   seg.End,
						Text:  seg.Text,
					})
				}
			}
		case "done":
			var donePayload ASRResult
			if uerr := json.Unmarshal([]byte(trimmed), &donePayload); uerr == nil {
				mu.Lock()
				result = donePayload
				gotDone = true
				mu.Unlock()
				if onEvent != nil {
					onEvent(ASREvent{
						Event:      "done",
						Text:       donePayload.Text,
						Language:   donePayload.Language,
						DeviceUsed: donePayload.DeviceUsed,
					})
				}
			}
		}
	})

	if errors.Is(err, context.Canceled) || errors.Is(runCtx.Err(), context.Canceled) {
		return ASRResult{}, context.Canceled
	}
	if err != nil {
		mu.Lock()
		captured := append([]string{}, lines...)
		mu.Unlock()
		return ASRResult{}, errorsx.New(errorsx.CodeUnknown, extractHelperError(captured, err.Error()), err.Error())
	}

	mu.Lock()
	defer mu.Unlock()
	if !gotDone {
		var parts []string
		for _, seg := range segments {
			parts = append(parts, seg.Text)
		}
		result.Text = strings.Join(parts, " ")
		result.Segments = segments
	}
	if len(result.Segments) == 0 && len(segments) > 0 {
		result.Segments = segments
	}
	if result.Segments == nil {
		result.Segments = []ASRSegment{}
	}
	if !isQwen {
		result.HasTimestamps = true
	}
	if result.HasTimestamps {
		result.SRT = FormatSRT(result.Segments)
	} else {
		result.SRT = ""
	}
	return result, nil
}

// StopASR 取消当前运行中的语音转写任务（含实时麦克风流式会话）。
func (s *Service) StopASR() {
	s.mu.Lock()
	cancel := s.asrCancel
	stream := s.asrStream
	s.mu.Unlock()
	if stream != nil {
		stream.forceCloseStdin()
	}
	if cancel != nil {
		cancel()
	}
}

// FormatSRT 将识别分段列表格式化为标准 SRT 字幕文本。
func FormatSRT(segments []ASRSegment) string {
	var b strings.Builder
	for i, seg := range segments {
		if i > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "%d\n%s --> %s\n%s\n", i+1, formatSRTTime(seg.Start), formatSRTTime(seg.End), strings.TrimSpace(seg.Text))
	}
	return b.String()
}

func formatSRTTime(seconds float64) string {
	if seconds < 0 || math.IsNaN(seconds) || math.IsInf(seconds, 0) {
		seconds = 0
	}
	totalMS := int64(math.Round(seconds * 1000.0))
	ms := totalMS % 1000
	totalSec := totalMS / 1000
	sec := totalSec % 60
	totalMin := totalSec / 60
	min := totalMin % 60
	hour := totalMin / 60
	return fmt.Sprintf("%02d:%02d:%02d,%03d", hour, min, sec, ms)
}
