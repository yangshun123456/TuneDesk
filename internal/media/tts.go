package media

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

const (
	maxTTSTextRunes = 5000
	minTTSSpeed     = 0.7
	maxTTSSpeed     = 1.5
	maxRefAudioSize = 50 * 1024 * 1024
)

// TTSVoice 描述 Kokoro 内置可选音色。
type TTSVoice struct {
	ID    string `json:"id"`
	Label string `json:"label"`
	Lang  string `json:"lang"`
}

// TTSRequest 描述一次文字转语音请求。
type TTSRequest struct {
	Text         string  `json:"text"`
	Voice        string  `json:"voice"`
	Lang         string  `json:"lang"`
	Speed        float64 `json:"speed"`
	Engine       string  `json:"engine,omitempty"`
	ModelID      string  `json:"model_id,omitempty"`
	Instruct     string  `json:"instruct,omitempty"`
	RefAudioPath string  `json:"ref_audio_path,omitempty"`
	RefText      string  `json:"ref_text,omitempty"`
	Device       string  `json:"device,omitempty"`
}

// TTSResult 描述合成完成后的 WAV 路径、试听 DataURL 与元信息。
type TTSResult struct {
	OutputPath   string  `json:"output_path"`
	AudioDataURL string  `json:"audio_data_url"`
	SampleRate   int     `json:"sample_rate"`
	DurationSec  float64 `json:"duration_sec"`
	DeviceUsed   string  `json:"device_used,omitempty"`
	Warning      string  `json:"warning,omitempty"`
}

// ListVoices 返回首版支持的全部 Kokoro 中英文音色（z / a / b）。
func ListVoices() []TTSVoice {
	return []TTSVoice{
		{ID: "zf_xiaobei", Label: "晓贝（中文女声）", Lang: "z"},
		{ID: "zf_xiaoni", Label: "晓妮（中文女声）", Lang: "z"},
		{ID: "zf_xiaoxiao", Label: "晓晓（中文女声）", Lang: "z"},
		{ID: "zf_xiaoyi", Label: "晓伊（中文女声）", Lang: "z"},
		{ID: "zm_yunjian", Label: "云健（中文男声）", Lang: "z"},
		{ID: "zm_yunxi", Label: "云希（中文男声）", Lang: "z"},
		{ID: "zm_yunxia", Label: "云夏（中文男声）", Lang: "z"},
		{ID: "zm_yunyang", Label: "云扬（中文男声）", Lang: "z"},
		{ID: "af_heart", Label: "Heart（美式女声）", Lang: "a"},
		{ID: "af_bella", Label: "Bella（美式女声）", Lang: "a"},
		{ID: "af_nicole", Label: "Nicole（美式女声）", Lang: "a"},
		{ID: "am_adam", Label: "Adam（美式男声）", Lang: "a"},
		{ID: "am_michael", Label: "Michael（美式男声）", Lang: "a"},
		{ID: "bf_emma", Label: "Emma（英式女声）", Lang: "b"},
		{ID: "bf_isabella", Label: "Isabella（英式女声）", Lang: "b"},
		{ID: "bm_george", Label: "George（英式男声）", Lang: "b"},
		{ID: "bm_lewis", Label: "Lewis（英式男声）", Lang: "b"},
	}
}

// Synthesize 执行本地 Kokoro 文本转语音并返回 WAV 文件路径与 base64 试听链接（同时最多 1 个任务）。
func (s *Service) Synthesize(ctx context.Context, req TTSRequest) (TTSResult, error) {
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return TTSResult{}, errorsx.New("invalid_tts_input", "请输入要合成的文本内容。", "empty text")
	}
	if len([]rune(text)) > maxTTSTextRunes {
		return TTSResult{}, errorsx.New("invalid_tts_input", "单次合成文本不能超过 5000 字符，请拆分后重试。", "text too long")
	}

	engine := strings.ToLower(strings.TrimSpace(req.Engine))
	if engine == "" {
		engine = EngineKokoro
	}

	if err := os.MkdirAll(s.paths.TTSOutputsDir, 0o755); err != nil {
		return TTSResult{}, fmt.Errorf("create tts outputs dir: %w", err)
	}
	outName := fmt.Sprintf("tts-%d.wav", time.Now().UnixNano())
	outPath := filepath.Join(s.paths.TTSOutputsDir, outName)

	var (
		spec      task.ProcessSpec
		taskTitle string
	)
	switch engine {
	case EngineKokoro:
		lang := strings.ToLower(strings.TrimSpace(req.Lang))
		if lang == "" {
			lang = "z"
		}
		if lang != "z" && lang != "a" && lang != "b" {
			return TTSResult{}, errorsx.New("invalid_tts_input", "首版仅支持中文（z）、美式英语（a）、英式英语（b）。", lang)
		}
		voice := strings.TrimSpace(req.Voice)
		if voice == "" {
			voice = "zf_xiaobei"
		}
		speed := req.Speed
		if speed == 0 {
			speed = 1.0
		}
		if math.IsNaN(speed) || math.IsInf(speed, 0) || speed < minTTSSpeed || speed > maxTTSSpeed {
			return TTSResult{}, errorsx.New("invalid_tts_input", "语速必须设置在 0.7 到 1.5 之间。", fmt.Sprintf("speed=%v", speed))
		}

		pythonPath := s.ttsPythonPath()
		if strings.TrimSpace(pythonPath) == "" || (s.ttsPythonFn == nil && !isRegularFile(pythonPath)) {
			return TTSResult{}, errorsx.New(
				errorsx.CodeMissingDependency,
				"语音合成环境尚未安装：请先点击「一键安装语音合成环境」。",
				"tts-venv python not found: "+pythonPath,
			)
		}
		helperScript := filepath.Join(s.paths.ScriptsDir, "tts_helper.py")
		if !isRegularFile(helperScript) {
			return TTSResult{}, errorsx.New(
				errorsx.CodeMissingDependency,
				"未找到内置脚本 tts_helper.py，请重启应用后重试。",
				helperScript,
			)
		}
		if err := os.MkdirAll(s.paths.TTSModelsDir, 0o755); err != nil {
			return TTSResult{}, fmt.Errorf("create tts models dir: %w", err)
		}

		ttsEnv := append([]string{}, s.buildEnv()...)
		ttsEnv = append(ttsEnv,
			"HF_HOME="+s.paths.TTSModelsDir,
			"HF_HUB_CACHE="+filepath.Join(s.paths.TTSModelsDir, "hub"),
		)
		taskTitle = "本地文字转语音 (" + voice + ")"
		spec = task.ProcessSpec{
			Cmd: pythonPath,
			Args: []string{
				helperScript,
				"synthesize",
				"--text=" + text,
				"--voice=" + voice,
				"--lang=" + lang,
				"--speed=" + strconv.FormatFloat(speed, 'f', 2, 64),
				"--output=" + outPath,
				"--cache-dir=" + s.paths.TTSModelsDir,
			},
			Env: ttsEnv,
		}

	case EngineQwen3TTS:
		ref, err := s.lookupModel(req.ModelID)
		if err != nil {
			return TTSResult{}, err
		}
		pythonPath, backend, helperScript, err := s.resolveQwenAudioRuntime(ref, "tts")
		if err != nil {
			return TTSResult{}, err
		}
		variant := strings.ToLower(strings.TrimSpace(ref.TTSModelType))
		switch variant {
		case "custom_voice":
			if strings.TrimSpace(req.Voice) == "" {
				return TTSResult{}, errorsx.New("invalid_tts_input", "CustomVoice 模式请选择或输入音色。", "empty voice")
			}
		case "voice_design":
			if strings.TrimSpace(req.Instruct) == "" {
				return TTSResult{}, errorsx.New("invalid_tts_input", "VoiceDesign 模式请填写音色描述（instruct）。", "empty instruct")
			}
		case "base":
			if err := validateRefAudioFile(req.RefAudioPath); err != nil {
				return TTSResult{}, err
			}
		default:
			return TTSResult{}, errorsx.New(
				"invalid_tts_input",
				"未识别的 Qwen3-TTS 变体（tts_model_type 必须为 custom_voice / voice_design / base）。",
				fmt.Sprintf("model=%s tts_model_type=%q", ref.ID, ref.TTSModelType),
			)
		}

		lang := strings.TrimSpace(req.Lang)
		if lang == "" {
			lang = "Chinese"
		}
		device := strings.ToLower(strings.TrimSpace(req.Device))
		if device == "" {
			device = "auto"
		}
		taskTitle = "Qwen3-TTS 合成 (" + variant + ")"
		args := []string{
			helperScript,
			"tts",
			"--backend=" + backend,
			"--model-dir=" + ref.LocalPath,
			"--text=" + text,
			"--output=" + outPath,
			"--language=" + lang,
			"--variant=" + variant,
			"--device=" + device,
		}
		if v := strings.TrimSpace(req.Voice); v != "" {
			args = append(args, "--speaker="+v)
		}
		if ins := strings.TrimSpace(req.Instruct); ins != "" {
			args = append(args, "--instruct="+ins)
		}
		if ra := strings.TrimSpace(req.RefAudioPath); ra != "" {
			args = append(args, "--ref-audio="+ra)
		}
		if rt := strings.TrimSpace(req.RefText); rt != "" {
			args = append(args, "--ref-text="+rt)
		}
		spec = task.ProcessSpec{
			Cmd:  pythonPath,
			Args: args,
			Env:  s.buildQwenOfflineEnv(),
		}

	default:
		return TTSResult{}, errorsx.New("invalid_tts_input", "不支持的语音合成引擎："+engine, engine)
	}

	s.mu.Lock()
	if s.ttsActive {
		s.mu.Unlock()
		return TTSResult{}, errorsx.New("tts_busy", "当前已有语音正在合成中，请等待完成或先点击停止。", "tts already running")
	}
	runCtx, cancel := context.WithCancel(ctx)
	s.ttsActive = true
	s.ttsCancel = cancel
	s.mu.Unlock()

	defer func() {
		cancel()
		s.mu.Lock()
		s.ttsActive = false
		s.ttsCancel = nil
		s.mu.Unlock()
	}()

	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(KindTTS, taskTitle)
		defer s.tasks.FinishLight(taskID)
	}

	var (
		mu       sync.Mutex
		lines    []string
		warnings []string
		doneRes  struct {
			OutputPath  string  `json:"output_path"`
			SampleRate  int     `json:"sample_rate"`
			DurationSec float64 `json:"duration_sec"`
			DeviceUsed  string  `json:"device_used"`
		}
	)

	err := s.runner()(runCtx, spec, func(stream, line string) {
		if s.tasks != nil && taskID != "" {
			s.tasks.AppendLog(taskID, stream, line)
		}
		trimmed := strings.TrimSpace(line)
		mu.Lock()
		lines = appendBounded(lines, trimmed)
		mu.Unlock()
		if stream == "stdout" && strings.HasPrefix(trimmed, "{") {
			var payload struct {
				Event       string  `json:"event"`
				Message     string  `json:"message"`
				OutputPath  string  `json:"output_path"`
				SampleRate  int     `json:"sample_rate"`
				DurationSec float64 `json:"duration_sec"`
				DeviceUsed  string  `json:"device_used"`
			}
			if uerr := json.Unmarshal([]byte(trimmed), &payload); uerr == nil {
				switch payload.Event {
				case "warning":
					if msg := strings.TrimSpace(payload.Message); msg != "" {
						mu.Lock()
						warnings = append(warnings, msg)
						mu.Unlock()
					}
				case "done":
					mu.Lock()
					doneRes.OutputPath = payload.OutputPath
					doneRes.SampleRate = payload.SampleRate
					doneRes.DurationSec = payload.DurationSec
					doneRes.DeviceUsed = payload.DeviceUsed
					mu.Unlock()
				}
			}
		}
	})

	if errors.Is(err, context.Canceled) || errors.Is(runCtx.Err(), context.Canceled) {
		_ = os.Remove(outPath)
		return TTSResult{}, context.Canceled
	}
	if err != nil {
		_ = os.Remove(outPath)
		mu.Lock()
		captured := append([]string{}, lines...)
		mu.Unlock()
		return TTSResult{}, errorsx.New(errorsx.CodeUnknown, extractHelperError(captured, err.Error()), err.Error())
	}

	wavBytes, err := os.ReadFile(outPath)
	if err != nil {
		return TTSResult{}, errorsx.New(errorsx.CodeUnknown, "语音合成完成但读取 WAV 文件失败。", err.Error())
	}

	sampleRate := doneRes.SampleRate
	if sampleRate <= 0 {
		sampleRate = 24000
	}
	return TTSResult{
		OutputPath:   outPath,
		AudioDataURL: "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(wavBytes),
		SampleRate:   sampleRate,
		DurationSec:  doneRes.DurationSec,
		DeviceUsed:   doneRes.DeviceUsed,
		Warning:      strings.Join(warnings, "\n"),
	}, nil
}

func validateRefAudioFile(refPath string) error {
	cleaned := strings.TrimSpace(refPath)
	if cleaned == "" {
		return errorsx.New("invalid_tts_input", "Base 克隆模式请选择参考音频文件。", "empty ref_audio_path")
	}
	info, err := os.Stat(cleaned)
	if err != nil || !info.Mode().IsRegular() {
		return errorsx.New("invalid_tts_input", "找不到指定的参考音频文件，请重新选择。", cleaned)
	}
	ext := strings.ToLower(filepath.Ext(cleaned))
	if !allowedAudioExts[ext] {
		return errorsx.New("invalid_tts_input", "不支持的参考音频格式：仅支持 wav / mp3 / m4a / flac / ogg / webm。", ext)
	}
	if info.Size() <= 0 {
		return errorsx.New("invalid_tts_input", "参考音频文件为空。", cleaned)
	}
	if info.Size() > maxRefAudioSize {
		return errorsx.New("invalid_tts_input", "参考音频文件超过 50 MiB 上限，请裁剪后再试。", fmt.Sprintf("size=%d", info.Size()))
	}
	return nil
}

// StopTTS 取消当前运行中的语音合成任务。
func (s *Service) StopTTS() {
	s.mu.Lock()
	cancel := s.ttsCancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// SaveWAVCopy 校验 srcPath 必须位于 TTSOutputsDir 内且无路径穿越，然后原子复制到 destPath。
func (s *Service) SaveWAVCopy(srcPath, destPath string) error {
	rawSrc := strings.TrimSpace(srcPath)
	rawDest := strings.TrimSpace(destPath)
	if rawSrc == "" || rawDest == "" {
		return errorsx.New("invalid_path", "源音频路径或保存目标路径不能为空。", "empty src or dest")
	}
	if strings.ToLower(filepath.Ext(rawSrc)) != ".wav" {
		return errorsx.New("invalid_path", "仅允许导出 WAV 格式的合成音频。", rawSrc)
	}
	if strings.Contains(rawSrc, "..") {
		return errorsx.New("invalid_path", "非法的音频源路径（禁止路径穿越）。", rawSrc)
	}

	baseAbs, err := filepath.Abs(s.paths.TTSOutputsDir)
	if err != nil {
		return err
	}
	srcAbs, err := filepath.Abs(filepath.Clean(rawSrc))
	if err != nil {
		return err
	}
	rel, err := filepath.Rel(baseAbs, srcAbs)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) || filepath.IsAbs(rel) {
		return errorsx.New("invalid_path", "拒绝访问超出合成音频目录的文件路径。", srcAbs)
	}

	info, err := os.Lstat(srcAbs)
	if err != nil || !info.Mode().IsRegular() {
		return errorsx.New("invalid_path", "找不到对应的合成音频文件或文件类型非法。", srcAbs)
	}
	if realBase, err := filepath.EvalSymlinks(baseAbs); err == nil {
		if realSrc, err := filepath.EvalSymlinks(srcAbs); err == nil {
			realRel, rerr := filepath.Rel(realBase, realSrc)
			if rerr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) || filepath.IsAbs(realRel) {
				return errorsx.New("invalid_path", "拒绝通过符号链接越界读取合成音频。", realSrc)
			}
		}
	}

	if err := os.MkdirAll(filepath.Dir(rawDest), 0o755); err != nil {
		return fmt.Errorf("create dest dir: %w", err)
	}
	srcFile, err := os.Open(srcAbs)
	if err != nil {
		return err
	}
	defer srcFile.Close()

	tmpFile, err := os.CreateTemp(filepath.Dir(rawDest), ".tts-export-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmpFile.Name()
	if _, err := io.Copy(tmpFile, srcFile); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, rawDest); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}

// SaveTranscriptFile 原子写出 TXT 或 SRT 字幕文本到用户指定的目标路径（仅限 .txt / .srt）。
func SaveTranscriptFile(destPath, content string) error {
	rawDest := strings.TrimSpace(destPath)
	if rawDest == "" {
		return errorsx.New("invalid_path", "保存目标路径不能为空。", "empty destPath")
	}
	ext := strings.ToLower(filepath.Ext(rawDest))
	if ext != ".txt" && ext != ".srt" {
		return errorsx.New("invalid_path", "仅允许导出 .txt 或 .srt 格式的文本字幕。", ext)
	}
	if err := os.MkdirAll(filepath.Dir(rawDest), 0o755); err != nil {
		return fmt.Errorf("create dest dir: %w", err)
	}
	tmpFile, err := os.CreateTemp(filepath.Dir(rawDest), ".asr-export-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmpFile.Name()
	if _, err := io.WriteString(tmpFile, content); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, rawDest); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}
