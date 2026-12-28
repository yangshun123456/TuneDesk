package media

import (
	"context"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/task"
)

func TestFormatSRT(t *testing.T) {
	segs := []ASRSegment{
		{Start: 0.0, End: 1.9999, Text: "第一句"},
		{Start: 3599.5, End: 3602.25, Text: "跨小时"},
	}
	got := FormatSRT(segs)
	want := "1\n00:00:00,000 --> 00:00:02,000\n第一句\n\n2\n00:59:59,500 --> 01:00:02,250\n跨小时\n"
	if got != want {
		t.Fatalf("FormatSRT mismatch:\nGOT:\n%q\nWANT:\n%q", got, want)
	}
}

func TestASRConcurrencyConflictAndCancel(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	audioPath := filepath.Join(tmp, "demo.wav")
	if err := os.WriteFile(audioPath, []byte("RIFFdemo"), 0o644); err != nil {
		t.Fatal(err)
	}
	helperPath := filepath.Join(paths.ScriptsDir, "asr_helper.py")
	if err := os.WriteFile(helperPath, []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	started := make(chan struct{})
	svc.asrPythonFn = func() string { return "/fake/python" }
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		close(started)
		<-ctx.Done()
		return ctx.Err()
	}

	var wg sync.WaitGroup
	var firstErr error
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, firstErr = svc.Transcribe(context.Background(), ASRRequest{
			AudioPath: audioPath,
			Model:     "small",
			Language:  "auto",
			Device:    "cpu",
		}, nil)
	}()

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("first ASR task did not start")
	}

	// 第二个并发任务应被拒绝
	_, conflictErr := svc.Transcribe(context.Background(), ASRRequest{
		AudioPath: audioPath,
		Model:     "small",
	}, nil)
	if conflictErr == nil || !strings.Contains(conflictErr.Error(), "正在转写") {
		t.Fatalf("expected busy conflict error, got %v", conflictErr)
	}

	svc.StopASR()
	wg.Wait()
	if !errors.Is(firstErr, context.Canceled) {
		t.Fatalf("expected context.Canceled after StopASR, got %v", firstErr)
	}
}

func TestTTSQwenOnlyRequiresLocalModel(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.SetModelLookup(func(id string) (ModelRef, error) {
		return ModelRef{}, errors.New("not found")
	})

	// 1) 未传 engine 且未传 model_id 时应默认走 qwen3-tts 并提示先下载选择本地 TTS 模型
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Text: "你好"}); err == nil || !strings.Contains(err.Error(), "Qwen3-TTS") {
		t.Fatalf("expected empty model_id error mentioning Qwen3-TTS, got %v", err)
	}

	// 2) 显式传入 kokoro 引擎应被拒绝
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "kokoro", Text: "你好"}); err == nil || !strings.Contains(err.Error(), "Kokoro") {
		t.Fatalf("expected kokoro engine rejection, got %v", err)
	}

	// 3) 传入不存在的 model_id 应明确报错
	if _, err := svc.Synthesize(context.Background(), TTSRequest{ModelID: "missing-tts", Text: "你好"}); err == nil || !strings.Contains(err.Error(), "未找到") {
		t.Fatalf("expected missing model_id error, got %v", err)
	}
}

func TestTTSSaveWAVCopyPathValidationAndDataURL(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(paths.ScriptsDir, "qwen_audio_helper.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	modelDir := filepath.Join(tmp, "qwen-tts-cv")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}

	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.goos = "darwin"
	svc.qwenAudioPythonFn = func() string { return "/fake/qwen-audio-py" }
	svc.SetModelLookup(func(id string) (ModelRef, error) {
		if id == "tts-cv" {
			return ModelRef{
				ID:           "tts-cv",
				LocalPath:    modelDir,
				ModelType:    "qwen3_tts",
				Format:       "hf",
				Capability:   "tts",
				TTSModelType: "custom_voice",
			}, nil
		}
		return ModelRef{}, errors.New("not found")
	})
	wavBytes := []byte("RIFF\x00\x00\x00\x00WAVEfmt ")
	var capturedArgs []string
	var capturedEnv []string
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		capturedArgs = append([]string{}, spec.Args...)
		capturedEnv = append([]string{}, spec.Env...)
		var outPath string
		for i := 0; i < len(spec.Args); i++ {
			if strings.HasPrefix(spec.Args[i], "--output=") {
				outPath = strings.TrimPrefix(spec.Args[i], "--output=")
				break
			}
			if spec.Args[i] == "--output" && i+1 < len(spec.Args) {
				outPath = spec.Args[i+1]
				break
			}
		}
		if err := os.WriteFile(outPath, wavBytes, 0o644); err != nil {
			return err
		}
		onLine("stdout", `{"event":"done","output_path":"`+strings.ReplaceAll(outPath, `\`, `\\`)+`","sample_rate":24000,"duration_sec":1.2,"device_used":"cpu"}`)
		return nil
	}

	res, err := svc.Synthesize(context.Background(), TTSRequest{
		ModelID: "tts-cv",
		Text:    "-10度也要播报",
		Voice:   "Vivian",
		Lang:    "Chinese",
	})
	if err != nil {
		t.Fatalf("Synthesize failed: %v", err)
	}
	foundTextFlag := false
	for _, a := range capturedArgs {
		if a == "--text=-10度也要播报" {
			foundTextFlag = true
		}
	}
	if !foundTextFlag {
		t.Fatalf("expected --text=<val> to protect leading dash, got args=%v", capturedArgs)
	}
	if !slices.Contains(capturedEnv, "HF_HUB_OFFLINE=1") {
		t.Fatalf("expected HF_HUB_OFFLINE=1 in Qwen TTS env, got %v", capturedEnv)
	}
	wantPrefix := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(wavBytes)
	if res.AudioDataURL != wantPrefix {
		t.Fatalf("unexpected AudioDataURL: %q", res.AudioDataURL)
	}

	// 拒绝 ../ 路径穿越与目录外路径
	outsideFile := filepath.Join(tmp, "outside.wav")
	if err := os.WriteFile(outsideFile, wavBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(tmp, "saved.wav")
	if err := svc.SaveWAVCopy(outsideFile, dest); err == nil {
		t.Fatal("expected outside source path to be rejected")
	}
	traversal := filepath.Join(paths.TTSOutputsDir, "..", "outside.wav")
	if err := svc.SaveWAVCopy(traversal, dest); err == nil {
		t.Fatal("expected traversal source path to be rejected")
	}
	if err := svc.SaveWAVCopy(res.OutputPath, dest); err != nil {
		t.Fatalf("expected valid TTS output copy to succeed, got %v", err)
	}
	copied, err := os.ReadFile(dest)
	if err != nil || string(copied) != string(wavBytes) {
		t.Fatalf("copied bytes mismatch, err=%v", err)
	}

	if err := SaveTranscriptFile(filepath.Join(tmp, "bad.exe"), "x"); err == nil {
		t.Fatal("expected SaveTranscriptFile to reject non-txt/srt extension")
	}
	srtPath := filepath.Join(tmp, "demo.srt")
	if err := SaveTranscriptFile(srtPath, "1\n00:00:00,000 --> 00:00:01,000\n你好\n"); err != nil {
		t.Fatalf("SaveTranscriptFile failed: %v", err)
	}
}

func TestASRQwenRoutingAndValidation(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	for _, script := range []string{"asr_helper.py", "qwen_audio_helper.py"} {
		if err := os.WriteFile(filepath.Join(paths.ScriptsDir, script), []byte("# stub\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	audioPath := filepath.Join(tmp, "clip.wav")
	if err := os.WriteFile(audioPath, []byte("RIFFdemo"), 0o644); err != nil {
		t.Fatal(err)
	}
	mlxDir := filepath.Join(tmp, "qwen-asr-mlx")
	hfDir := filepath.Join(tmp, "qwen-asr-hf")
	for _, d := range []string{mlxDir, hfDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	models := map[string]ModelRef{
		"m-mlx": {ID: "m-mlx", RepoID: "mlx-community/Qwen3-ASR-0.6B-4bit", LocalPath: mlxDir, ModelType: "qwen3_asr", Format: "mlx", Capability: "asr"},
		"m-hf":  {ID: "m-hf", RepoID: "Qwen/Qwen3-ASR-0.6B", LocalPath: hfDir, ModelType: "qwen3_asr", Format: "hf", Capability: "asr"},
		"m-tts": {ID: "m-tts", RepoID: "Qwen/Qwen3-TTS-12Hz-0.6B-Base", LocalPath: hfDir, ModelType: "qwen3_tts", Format: "hf", Capability: "tts", TTSModelType: "base"},
		"m-gone": {ID: "m-gone", RepoID: "Qwen/gone", LocalPath: filepath.Join(tmp, "missing"), ModelType: "qwen3_asr", Format: "hf", Capability: "llm"},
	}

	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.goos = "darwin"
	svc.asrPythonFn = func() string { return "/fake/asr-py" }
	svc.mlxAudioPythonFn = func() string { return "/fake/mlx-audio-py" }
	svc.qwenAudioPythonFn = func() string { return "/fake/qwen-audio-py" }
	svc.SetModelLookup(func(id string) (ModelRef, error) {
		m, ok := models[id]
		if !ok {
			return ModelRef{}, errors.New("not found")
		}
		return m, nil
	})

	var lastSpec task.ProcessSpec
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		lastSpec = spec
		if strings.HasSuffix(spec.Args[0], "asr_helper.py") {
			onLine("stdout", `{"event":"done","text":"hi","language":"en","duration_sec":1.0,"device_used":"cpu","segments":[{"start":0,"end":1,"text":"hi"}]}`)
			return nil
		}
		onLine("stdout", `{"event":"done","text":"无时间戳结果","language":"Chinese","duration_sec":0,"device_used":"mlx","has_timestamps":false,"segments":[{"start":0,"end":0,"text":"无时间戳结果"}]}`)
		return nil
	}

	// 1) 默认 faster-whisper 保持 HasTimestamps == true
	fwRes, err := svc.Transcribe(context.Background(), ASRRequest{AudioPath: audioPath, Model: "small"}, nil)
	if err != nil {
		t.Fatalf("faster-whisper failed: %v", err)
	}
	if !fwRes.HasTimestamps || fwRes.SRT == "" || lastSpec.Cmd != "/fake/asr-py" {
		t.Fatalf("unexpected faster-whisper result: %+v spec=%+v", fwRes, lastSpec)
	}

	// 2) macOS + mlx 模型 -> mlx-audio-venv + HF_HUB_OFFLINE=1 + 无时间戳 SRT 为空
	mlxRes, err := svc.Transcribe(context.Background(), ASRRequest{Engine: "qwen3-asr", ModelID: "m-mlx", AudioPath: audioPath}, nil)
	if err != nil {
		t.Fatalf("qwen mlx asr failed: %v", err)
	}
	if lastSpec.Cmd != "/fake/mlx-audio-py" || !slices.Contains(lastSpec.Args, "--backend=mlx") || !slices.Contains(lastSpec.Args, "--model-dir="+mlxDir) {
		t.Fatalf("unexpected mlx spec: %+v", lastSpec)
	}
	if !slices.Contains(lastSpec.Env, "HF_HUB_OFFLINE=1") {
		t.Fatalf("expected HF_HUB_OFFLINE=1 in env")
	}
	if mlxRes.HasTimestamps || mlxRes.SRT != "" {
		t.Fatalf("expected HasTimestamps=false and empty SRT, got %+v", mlxRes)
	}

	// 3) macOS + hf 模型 -> qwen-audio-venv
	if _, err := svc.Transcribe(context.Background(), ASRRequest{Engine: "qwen3-asr", ModelID: "m-hf", AudioPath: audioPath}, nil); err != nil {
		t.Fatalf("qwen hf asr failed: %v", err)
	}
	if lastSpec.Cmd != "/fake/qwen-audio-py" || !slices.Contains(lastSpec.Args, "--backend=torch") {
		t.Fatalf("unexpected hf spec: %+v", lastSpec)
	}

	// 4) Windows + mlx 模型 -> 拒绝
	svc.goos = "windows"
	if _, err := svc.Transcribe(context.Background(), ASRRequest{Engine: "qwen3-asr", ModelID: "m-mlx", AudioPath: audioPath}, nil); err == nil || !strings.Contains(err.Error(), "macOS") {
		t.Fatalf("expected Windows mlx rejection, got %v", err)
	}
	svc.goos = "darwin"

	// 5) 目录缺失必须报「找不到对应的本地模型目录」（而非类别不匹配）
	if _, err := svc.Transcribe(context.Background(), ASRRequest{Engine: "qwen3-asr", ModelID: "m-gone", AudioPath: audioPath}, nil); err == nil || !strings.Contains(err.Error(), "找不到对应的本地模型目录") {
		t.Fatalf("expected missing dir error for m-gone, got %v", err)
	}
	// 6) 错配能力 / 未知 model_id
	for _, badID := range []string{"m-tts", "missing-id", ""} {
		if _, err := svc.Transcribe(context.Background(), ASRRequest{Engine: "qwen3-asr", ModelID: badID, AudioPath: audioPath}, nil); err == nil {
			t.Fatalf("expected error for invalid ModelID %q", badID)
		}
	}
}

func TestTTSQwenRoutingAndValidation(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(paths.ScriptsDir, "qwen_audio_helper.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	modelDir := filepath.Join(tmp, "qwen-tts")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	refWav := filepath.Join(tmp, "ref.wav")
	if err := os.WriteFile(refWav, []byte("RIFFref"), 0o644); err != nil {
		t.Fatal(err)
	}
	badRef := filepath.Join(tmp, "ref.txt")
	if err := os.WriteFile(badRef, []byte("txt"), 0o644); err != nil {
		t.Fatal(err)
	}

	models := map[string]ModelRef{
		"tts-cv":  {ID: "tts-cv", LocalPath: modelDir, ModelType: "qwen3_tts", Format: "hf", Capability: "tts", TTSModelType: "custom_voice"},
		"tts-vd":  {ID: "tts-vd", LocalPath: modelDir, ModelType: "qwen3_tts", Format: "hf", Capability: "tts", TTSModelType: "voice_design"},
		"tts-b":   {ID: "tts-b", LocalPath: modelDir, ModelType: "qwen3_tts", Format: "hf", Capability: "tts", TTSModelType: "base"},
		"tts-unk": {ID: "tts-unk", LocalPath: modelDir, ModelType: "qwen3_tts", Format: "hf", Capability: "tts", TTSModelType: ""},
		"asr-1":   {ID: "asr-1", LocalPath: modelDir, ModelType: "qwen3_asr", Format: "hf", Capability: "asr"},
	}

	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.goos = "darwin"
	svc.qwenAudioPythonFn = func() string { return "/fake/qwen-audio-py" }
	svc.SetModelLookup(func(id string) (ModelRef, error) {
		m, ok := models[id]
		if !ok {
			return ModelRef{}, errors.New("not found")
		}
		return m, nil
	})

	wavBytes := []byte("RIFF\x00\x00\x00\x00WAVEfmt ")
	var lastSpec task.ProcessSpec
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		lastSpec = spec
		var outPath string
		for _, a := range spec.Args {
			if strings.HasPrefix(a, "--output=") {
				outPath = strings.TrimPrefix(a, "--output=")
			}
		}
		if err := os.WriteFile(outPath, wavBytes, 0o644); err != nil {
			return err
		}
		onLine("stdout", `{"event":"warning","message":"已回退 CPU 模式"}`)
		onLine("stdout", `{"event":"done","output_path":"`+strings.ReplaceAll(outPath, `\`, `\\`)+`","sample_rate":24000,"duration_sec":1.0,"samples":24000,"device_used":"cpu"}`)
		return nil
	}

	// 变体校验
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "qwen3-tts", ModelID: "tts-cv", Text: "hi", Voice: ""}); err == nil {
		t.Fatal("expected custom_voice without Voice to fail")
	}
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "qwen3-tts", ModelID: "tts-vd", Text: "hi", Instruct: ""}); err == nil {
		t.Fatal("expected voice_design without Instruct to fail")
	}
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "qwen3-tts", ModelID: "tts-b", Text: "hi", RefAudioPath: badRef}); err == nil {
		t.Fatal("expected base with invalid ref audio ext to fail")
	}
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "qwen3-tts", ModelID: "tts-unk", Text: "hi"}); err == nil {
		t.Fatal("expected unknown tts_model_type to fail")
	}
	if _, err := svc.Synthesize(context.Background(), TTSRequest{Engine: "qwen3-tts", ModelID: "asr-1", Text: "hi"}); err == nil {
		t.Fatal("expected asr model passed to tts to fail")
	}

	// base 允许空 ref_text，且透传 device / warning / device_used
	res, err := svc.Synthesize(context.Background(), TTSRequest{
		Engine:       "qwen3-tts",
		ModelID:      "tts-b",
		Text:         "克隆语音",
		Lang:         "Chinese",
		RefAudioPath: refWav,
		RefText:      "",
		Device:       "auto",
	})
	if err != nil {
		t.Fatalf("qwen tts base failed: %v", err)
	}
	if res.DeviceUsed != "cpu" || !strings.Contains(res.Warning, "CPU") {
		t.Fatalf("expected device_used=cpu and warning, got %+v", res)
	}
	if !slices.Contains(lastSpec.Env, "HF_HUB_OFFLINE=1") || !slices.Contains(lastSpec.Args, "--variant=base") || !slices.Contains(lastSpec.Args, "--device=auto") {
		t.Fatalf("unexpected qwen tts spec: %+v", lastSpec)
	}
}
