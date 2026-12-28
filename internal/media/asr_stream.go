package media

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	maxASRStreamChunkBytes = 128 * 1024
	asrStreamStopGrace     = 30 * time.Second
	asrStreamForceGrace    = 5 * time.Second
)

// ASRStreamRequest 描述一次实时麦克风流式转写会话的启动参数。
type ASRStreamRequest struct {
	Engine   string `json:"engine,omitempty"`
	Model    string `json:"model"`
	ModelID  string `json:"model_id,omitempty"`
	Language string `json:"language"`
	Device   string `json:"device"`
}

type asrStreamSession struct {
	cancel    context.CancelFunc
	startedCh chan struct{}
	doneCh    chan struct{}

	startOnce sync.Once

	writeMu      sync.Mutex
	stdinW       io.WriteCloser
	stopping     bool
	closed       bool
	forceStopped bool

	stateMu   sync.Mutex
	lines     []string
	segments  []ASRSegment
	result    ASRResult
	gotDone   bool
	runErr    error
	canceled  bool
	sawErrEv  bool
}

func (sess *asrStreamSession) markStarted(w io.WriteCloser) {
	sess.writeMu.Lock()
	if sess.closed {
		sess.writeMu.Unlock()
		if w != nil {
			_ = w.Close()
		}
		sess.startOnce.Do(func() { close(sess.startedCh) })
		return
	}
	sess.stdinW = w
	sess.writeMu.Unlock()
	sess.startOnce.Do(func() { close(sess.startedCh) })
}

func (sess *asrStreamSession) writeLine(payload []byte) error {
	sess.writeMu.Lock()
	defer sess.writeMu.Unlock()
	if sess.stopping {
		return errorsx.New("asr_stream_stopping", "实时转写会话正在收尾定稿，不再接收新音频。", "stream is stopping")
	}
	if sess.closed || sess.stdinW == nil {
		return errorsx.New("asr_stream_closed", "实时转写会话已关闭，无法写入音频。", "stream stdin closed")
	}
	if _, err := sess.stdinW.Write(payload); err != nil {
		return errorsx.New("asr_stream_write_failed", "写入实时音频流失败（转写进程可能已退出）。", err.Error())
	}
	return nil
}

func (sess *asrStreamSession) beginStopAndSendCmd() (bool, error) {
	sess.writeMu.Lock()
	defer sess.writeMu.Unlock()
	if sess.stopping {
		return false, errorsx.New("asr_stream_stopping", "正在停止并定稿中，请勿重复点击。", "duplicate stop")
	}
	if sess.closed {
		return false, errorsx.New("asr_stream_closed", "实时转写会话已结束。", "stream already closed")
	}
	sess.stopping = true
	if sess.stdinW != nil {
		_, _ = io.WriteString(sess.stdinW, "{\"cmd\":\"stop\"}\n")
		_ = sess.stdinW.Close()
		sess.stdinW = nil
	}
	sess.closed = true
	return true, nil
}

func (sess *asrStreamSession) cleanupStdin() {
	sess.writeMu.Lock()
	sess.stopping = true
	sess.closed = true
	w := sess.stdinW
	sess.stdinW = nil
	sess.writeMu.Unlock()
	if w != nil {
		_ = w.Close()
	}
}

func (sess *asrStreamSession) forceCloseStdin() {
	sess.writeMu.Lock()
	sess.stopping = true
	sess.closed = true
	sess.forceStopped = true
	w := sess.stdinW
	sess.stdinW = nil
	sess.writeMu.Unlock()
	if w != nil {
		_ = w.Close()
	}
}

// StartASRStream 启动常驻 ASR 流式会话，与文件转写共享 s.asrActive 并发槽（上限 1）。
func (s *Service) StartASRStream(ctx context.Context, req ASRStreamRequest, onEvent func(ASREvent)) error {
	engine := strings.ToLower(strings.TrimSpace(req.Engine))
	if engine == "" {
		engine = EngineFasterWhisper
	}

	var (
		spec      task.ProcessSpec
		taskTitle string
	)
	switch engine {
	case EngineFasterWhisper:
		pythonPath := s.asrPythonPath()
		if strings.TrimSpace(pythonPath) == "" || (s.asrPythonFn == nil && !isRegularFile(pythonPath)) {
			return errorsx.New(
				errorsx.CodeMissingDependency,
				"语音识别环境尚未安装：请先点击「一键安装语音识别环境」。",
				"asr-venv python not found: "+pythonPath,
			)
		}
		helperScript := filepath.Join(s.paths.ScriptsDir, "asr_helper.py")
		if !isRegularFile(helperScript) {
			return errorsx.New(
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
			return fmt.Errorf("create asr models dir: %w", err)
		}
		taskTitle = "实时语音转文字 (" + model + ")"
		spec = task.ProcessSpec{
			Cmd: pythonPath,
			Args: []string{
				helperScript,
				"stream",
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
			return err
		}
		pythonPath, backend, helperScript, err := s.resolveQwenAudioRuntime(ref, "asr")
		if err != nil {
			return err
		}
		language := strings.TrimSpace(req.Language)
		if language == "" {
			language = "auto"
		}
		device := strings.TrimSpace(req.Device)
		if device == "" {
			device = "auto"
		}
		taskTitle = "Qwen3-ASR 实时转写"
		spec = task.ProcessSpec{
			Cmd: pythonPath,
			Args: []string{
				helperScript,
				"stream",
				"--backend=" + backend,
				"--model-dir=" + ref.LocalPath,
				"--language=" + language,
				"--device=" + device,
			},
			Env: s.buildQwenOfflineEnv(),
		}

	default:
		return errorsx.New("invalid_asr_engine", "不支持的语音识别引擎："+engine, engine)
	}

	s.mu.Lock()
	if s.asrActive {
		s.mu.Unlock()
		return errorsx.New("asr_busy", "当前已有音频正在转写中，请等待完成或先点击停止。", "asr already running")
	}
	runCtx, cancel := context.WithCancel(ctx)
	sess := &asrStreamSession{
		cancel:    cancel,
		startedCh: make(chan struct{}),
		doneCh:    make(chan struct{}),
	}
	s.asrActive = true
	s.asrCancel = cancel
	s.asrStream = sess
	s.mu.Unlock()

	spec.OnStdin = sess.markStarted

	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(KindASR, taskTitle)
	}

	go func() {
		var pendingErrMsg string
		defer func() {
			sess.cleanupStdin()
			cancel()
			if s.tasks != nil && taskID != "" {
				s.tasks.FinishLight(taskID)
			}
			s.mu.Lock()
			if s.asrStream == sess {
				s.asrStream = nil
				s.asrActive = false
				s.asrCancel = nil
			}
			s.mu.Unlock()
			close(sess.doneCh)
			if pendingErrMsg != "" && onEvent != nil {
				onEvent(ASREvent{Event: "error", Message: pendingErrMsg})
			}
		}()

		err := s.runner()(runCtx, spec, func(stream, line string) {
			if s.tasks != nil && taskID != "" {
				s.tasks.AppendLog(taskID, stream, line)
			}
			trimmed := strings.TrimSpace(line)
			sess.stateMu.Lock()
			sess.lines = appendBounded(sess.lines, trimmed)
			sess.stateMu.Unlock()

			if stream != "stdout" || !strings.HasPrefix(trimmed, "{") {
				return
			}
			var raw map[string]any
			if uerr := json.Unmarshal([]byte(trimmed), &raw); uerr != nil {
				return
			}
			evName, _ := raw["event"].(string)
			switch evName {
			case "ready":
				devUsed, _ := raw["device_used"].(string)
				if onEvent != nil {
					onEvent(ASREvent{Event: "ready", DeviceUsed: devUsed})
				}
			case "progress", "warning":
				msg, _ := raw["message"].(string)
				if onEvent != nil {
					onEvent(ASREvent{Event: evName, Message: msg})
				}
			case "partial":
				var ev ASREvent
				if uerr := json.Unmarshal([]byte(trimmed), &ev); uerr == nil {
					ev.Event = "partial"
					ev.IsFinal = false
					if onEvent != nil {
						onEvent(ev)
					}
				}
			case "segment":
				var seg ASRSegment
				if uerr := json.Unmarshal([]byte(trimmed), &seg); uerr == nil {
					sess.stateMu.Lock()
					sess.segments = append(sess.segments, seg)
					sess.stateMu.Unlock()
					if onEvent != nil {
						onEvent(ASREvent{
							Event:         "segment",
							Start:         seg.Start,
							End:           seg.End,
							Text:          seg.Text,
							IsFinal:       true,
							HasTimestamps: true,
						})
					}
				}
			case "done":
				var donePayload ASRResult
				if uerr := json.Unmarshal([]byte(trimmed), &donePayload); uerr == nil {
					donePayload.HasTimestamps = true
					sess.stateMu.Lock()
					sess.result = donePayload
					sess.gotDone = true
					sess.stateMu.Unlock()
					if onEvent != nil {
						onEvent(ASREvent{
							Event:         "done",
							Text:          donePayload.Text,
							Language:      donePayload.Language,
							DeviceUsed:    donePayload.DeviceUsed,
							HasTimestamps: true,
						})
					}
				}
			case "error":
				msg, _ := raw["message"].(string)
				sess.stateMu.Lock()
				sess.sawErrEv = true
				sess.stateMu.Unlock()
				if onEvent != nil {
					onEvent(ASREvent{Event: "error", Message: msg})
				}
			}
		})

		isCanceled := errors.Is(err, context.Canceled) || errors.Is(runCtx.Err(), context.Canceled)
		sess.stateMu.Lock()
		sess.runErr = err
		sess.canceled = isCanceled
		sawErr := sess.sawErrEv
		captured := append([]string{}, sess.lines...)
		sess.stateMu.Unlock()

		if err != nil && !isCanceled && !sawErr && onEvent != nil {
			pendingErrMsg = extractHelperError(captured, err.Error())
		}
	}()

	select {
	case <-sess.startedCh:
		sess.writeMu.Lock()
		forceStopped := sess.forceStopped
		sess.writeMu.Unlock()
		if forceStopped || ctx.Err() != nil {
			sess.forceCloseStdin()
			cancel()
			<-sess.doneCh
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return context.Canceled
		}
		return nil
	case <-sess.doneCh:
		sess.stateMu.Lock()
		err := sess.runErr
		canceled := sess.canceled
		captured := append([]string{}, sess.lines...)
		sess.stateMu.Unlock()
		if canceled || errors.Is(err, context.Canceled) {
			return context.Canceled
		}
		if err != nil {
			return errorsx.New(errorsx.CodeUnknown, extractHelperError(captured, err.Error()), err.Error())
		}
		return errorsx.New(errorsx.CodeUnknown, "实时转写进程意外提前退出，未能启动会话。", "stream exited before OnStdin")
	}
}

// PushASRStreamChunk 校验单帧 16kHz 单声道 PCM16 base64 数据（<= 128 KiB，偶数字节）并写入流式子进程 stdin。
func (s *Service) PushASRStreamChunk(pcmBase64 string) error {
	s.mu.Lock()
	sess := s.asrStream
	s.mu.Unlock()
	if sess == nil {
		return errorsx.New("asr_stream_closed", "当前没有活跃的实时转写会话。", "no active stream")
	}
	trimmed := strings.TrimSpace(pcmBase64)
	if trimmed == "" {
		return errorsx.New("invalid_audio", "音频分片不能为空。", "empty pcm_b64")
	}
	pcmBytes, err := base64.StdEncoding.DecodeString(trimmed)
	if err != nil {
		return errorsx.New("invalid_audio", "音频分片 base64 解码失败。", err.Error())
	}
	if len(pcmBytes) == 0 {
		return errorsx.New("invalid_audio", "音频分片为空。", "zero decoded bytes")
	}
	if len(pcmBytes)%2 != 0 {
		return errorsx.New("invalid_audio", "音频分片长度必须为偶数字节（PCM16）。", fmt.Sprintf("len=%d", len(pcmBytes)))
	}
	if len(pcmBytes) > maxASRStreamChunkBytes {
		return errorsx.New("invalid_audio", "音频分片超过 128 KiB 上限。", fmt.Sprintf("len=%d", len(pcmBytes)))
	}

	line, err := json.Marshal(struct {
		Cmd        string `json:"cmd"`
		PCMB64     string `json:"pcm_b64"`
		SampleRate int    `json:"sample_rate"`
	}{
		Cmd:        "audio",
		PCMB64:     trimmed,
		SampleRate: 16000,
	})
	if err != nil {
		return err
	}
	return sess.writeLine(append(line, '\n'))
}

// StopASRStream 优雅停止流式转写会话，等待子进程排空尾句（最长 30s），超时强制回收进程树。
func (s *Service) StopASRStream() (ASRResult, error) {
	s.mu.Lock()
	sess := s.asrStream
	s.mu.Unlock()
	if sess == nil {
		return ASRResult{}, errorsx.New("asr_stream_closed", "当前没有活跃的实时转写会话。", "no active stream")
	}

	ok, err := sess.beginStopAndSendCmd()
	if !ok {
		return ASRResult{}, err
	}

	timer := time.NewTimer(asrStreamStopGrace)
	defer timer.Stop()
	select {
	case <-sess.doneCh:
	case <-timer.C:
		sess.cancel()
		forceTimer := time.NewTimer(asrStreamForceGrace)
		defer forceTimer.Stop()
		select {
		case <-sess.doneCh:
		case <-forceTimer.C:
		}
	}

	sess.stateMu.Lock()
	defer sess.stateMu.Unlock()

	if sess.runErr != nil && !sess.canceled && !sess.gotDone {
		return ASRResult{}, errorsx.New(errorsx.CodeUnknown, extractHelperError(sess.lines, sess.runErr.Error()), sess.runErr.Error())
	}

	res := sess.result
	if !sess.gotDone {
		parts := make([]string, 0, len(sess.segments))
		for _, seg := range sess.segments {
			parts = append(parts, seg.Text)
		}
		res.Text = strings.Join(parts, " ")
		res.Segments = append([]ASRSegment{}, sess.segments...)
	}
	if len(res.Segments) == 0 && len(sess.segments) > 0 {
		res.Segments = append([]ASRSegment{}, sess.segments...)
	}
	if res.Segments == nil {
		res.Segments = []ASRSegment{}
	}
	res.HasTimestamps = true
	res.SRT = FormatSRT(res.Segments)
	return res, nil
}
