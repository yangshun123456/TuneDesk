package media

import (
	"context"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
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

func TestTTSSaveWAVCopyPathValidationAndDataURL(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	helperPath := filepath.Join(paths.ScriptsDir, "tts_helper.py")
	if err := os.WriteFile(helperPath, []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.ttsPythonFn = func() string { return "/fake/python" }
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
		onLine("stdout", `{"event":"done","output_path":"`+strings.ReplaceAll(outPath, `\`, `\\`)+`","sample_rate":24000,"duration_sec":1.2,"samples":28800}`)
		return nil
	}

	res, err := svc.Synthesize(context.Background(), TTSRequest{
		Text:  "-10度也要播报",
		Voice: "zf_xiaobei",
		Lang:  "z",
		Speed: 1.0,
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
	foundHFHome := false
	for _, e := range capturedEnv {
		if e == "HF_HOME="+paths.TTSModelsDir {
			foundHFHome = true
		}
	}
	if !foundHFHome {
		t.Fatalf("expected HF_HOME=%s in TTS env", paths.TTSModelsDir)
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
