package media

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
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

func setupASRStreamTestSvc(t *testing.T) (*Service, string, string) {
	t.Helper()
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
	modelDir := filepath.Join(tmp, "qwen-asr")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	envSvc := env.NewService(paths, nil, config.TokenStore{}, nil)
	svc := NewService(paths, envSvc, nil)
	svc.goos = "darwin"
	svc.asrPythonFn = func() string { return "/fake/asr-py" }
	svc.mlxAudioPythonFn = func() string { return "/fake/mlx-py" }
	svc.qwenAudioPythonFn = func() string { return "/fake/qwen-py" }
	svc.SetModelLookup(func(id string) (ModelRef, error) {
		switch id {
		case "m-mlx":
			return ModelRef{ID: "m-mlx", LocalPath: modelDir, ModelType: "qwen3_asr", Format: "mlx", Capability: "asr"}, nil
		case "m-hf":
			return ModelRef{ID: "m-hf", LocalPath: modelDir, ModelType: "qwen3_asr", Format: "hf", Capability: "asr"}, nil
		default:
			return ModelRef{}, errors.New("not found")
		}
	})
	return svc, tmp, modelDir
}

func TestASRStreamConcurrencyConflictWithFileASR(t *testing.T) {
	svc, tmp, _ := setupASRStreamTestSvc(t)
	audioPath := filepath.Join(tmp, "clip.wav")
	if err := os.WriteFile(audioPath, []byte("RIFFdemo"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		r, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		defer r.Close()
		onLine("stdout", `{"event":"ready","device_used":"cpu"}`)
		<-ctx.Done()
		return ctx.Err()
	}

	// 1) 流活跃期间 Transcribe 必须报 asr_busy
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "small"}, nil); err != nil {
		t.Fatalf("StartASRStream failed: %v", err)
	}
	if _, err := svc.Transcribe(context.Background(), ASRRequest{AudioPath: audioPath, Model: "small"}, nil); err == nil || !strings.Contains(err.Error(), "正在转写") {
		t.Fatalf("expected busy error during active stream, got %v", err)
	}
	svc.StopASR()
	waitDeadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(waitDeadline) {
		svc.mu.Lock()
		active := svc.asrActive
		svc.mu.Unlock()
		if !active {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}

	// 2) 文件转写活跃期间 StartASRStream 必须报 asr_busy
	fileStarted := make(chan struct{})
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		close(fileStarted)
		<-ctx.Done()
		return ctx.Err()
	}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, _ = svc.Transcribe(context.Background(), ASRRequest{AudioPath: audioPath, Model: "small"}, nil)
	}()
	<-fileStarted
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "small"}, nil); err == nil || !strings.Contains(err.Error(), "正在转写") {
		t.Fatalf("expected busy error when file ASR active, got %v", err)
	}
	svc.StopASR()
	wg.Wait()
}

func TestASRStreamPushChunkValidation(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)

	// 无活跃会话
	if err := svc.PushASRStreamChunk(base64.StdEncoding.EncodeToString([]byte{0, 0})); err == nil {
		t.Fatal("expected error when no stream active")
	}

	var mu sync.Mutex
	var received []string
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		r, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		sc := bufio.NewScanner(r)
		for sc.Scan() {
			mu.Lock()
			received = append(received, sc.Text())
			mu.Unlock()
		}
		_ = r.Close()
		return nil
	}
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, nil); err != nil {
		t.Fatal(err)
	}
	defer svc.StopASR()

	if err := svc.PushASRStreamChunk(""); err == nil {
		t.Fatal("expected empty base64 rejected")
	}
	if err := svc.PushASRStreamChunk("!!!bad!!!"); err == nil {
		t.Fatal("expected invalid base64 rejected")
	}
	if err := svc.PushASRStreamChunk(base64.StdEncoding.EncodeToString([]byte{1, 2, 3})); err == nil {
		t.Fatal("expected odd-length pcm rejected")
	}
	if err := svc.PushASRStreamChunk(base64.StdEncoding.EncodeToString(make([]byte, maxASRStreamChunkBytes+2))); err == nil {
		t.Fatal("expected oversized chunk rejected")
	}
	mu.Lock()
	count := len(received)
	mu.Unlock()
	if count != 0 {
		t.Fatalf("invalid chunks must not be written to stdin, got %d lines", count)
	}
}

func TestASRStreamHappyPathAndSRT(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	var mu sync.Mutex
	var events []ASREvent
	var stdinLines []string
	var lastSpec task.ProcessSpec

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		lastSpec = spec
		r, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		onLine("stdout", `{"event":"progress","message":"加载模型中"}`)
		onLine("stdout", `{"event":"ready","device_used":"mlx"}`)
		sc := bufio.NewScanner(r)
		for sc.Scan() {
			line := sc.Text()
			mu.Lock()
			stdinLines = append(stdinLines, line)
			mu.Unlock()
			var cmd map[string]any
			if json.Unmarshal([]byte(line), &cmd) == nil && cmd["cmd"] == "audio" {
				onLine("stdout", `{"event":"partial","start":0.0,"end":0.5,"text":"你好"}`)
			}
			if json.Unmarshal([]byte(line), &cmd) == nil && cmd["cmd"] == "stop" {
				onLine("stdout", `{"event":"segment","start":0.0,"end":1.2,"text":"你好世界"}`)
				onLine("stdout", `{"event":"done","text":"你好世界","language":"Chinese","duration_sec":1.2,"device_used":"mlx","has_timestamps":true,"segments":[{"start":0.0,"end":1.2,"text":"你好世界"}]}`)
				break
			}
		}
		_ = r.Close()
		return nil
	}

	err := svc.StartASRStream(context.Background(), ASRStreamRequest{
		Engine:  EngineQwen3ASR,
		ModelID: "m-mlx",
		Device:  "auto",
	}, func(ev ASREvent) {
		mu.Lock()
		events = append(events, ev)
		mu.Unlock()
	})
	if err != nil {
		t.Fatalf("StartASRStream failed: %v", err)
	}
	if !slices.Contains(lastSpec.Args, "stream") || !slices.Contains(lastSpec.Env, "HF_HUB_OFFLINE=1") {
		t.Fatalf("unexpected spec: %+v", lastSpec)
	}

	pcmB64 := base64.StdEncoding.EncodeToString([]byte{0, 1, 2, 3})
	if err := svc.PushASRStreamChunk(pcmB64); err != nil {
		t.Fatalf("PushASRStreamChunk failed: %v", err)
	}
	res, err := svc.StopASRStream()
	if err != nil {
		t.Fatalf("StopASRStream failed: %v", err)
	}
	if !res.HasTimestamps || !strings.Contains(res.SRT, "00:00:00,000 --> 00:00:01,200") || res.Text != "你好世界" {
		t.Fatalf("unexpected result: %+v", res)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(stdinLines) != 2 || !strings.Contains(stdinLines[0], `"cmd":"audio"`) || !strings.Contains(stdinLines[1], `"cmd":"stop"`) {
		t.Fatalf("unexpected stdin lines: %v", stdinLines)
	}
	gotNames := make([]string, 0, len(events))
	for _, ev := range events {
		gotNames = append(gotNames, ev.Event)
	}
	for _, want := range []string{"progress", "ready", "partial", "segment", "done"} {
		if !slices.Contains(gotNames, want) {
			t.Fatalf("missing event %q in %v", want, gotNames)
		}
	}
}

func TestASRStreamStoppingAndDoubleStopSafe(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	stopSeen := make(chan struct{})
	releaseStop := make(chan struct{})

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		r, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		sc := bufio.NewScanner(r)
		for sc.Scan() {
			if strings.Contains(sc.Text(), `"stop"`) {
				close(stopSeen)
				<-releaseStop
				onLine("stdout", `{"event":"done","text":"done","language":"zh","duration_sec":0.5,"device_used":"cpu","has_timestamps":true,"segments":[]}`)
				break
			}
		}
		_ = r.Close()
		return nil
	}
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, nil); err != nil {
		t.Fatal(err)
	}

	firstDone := make(chan error, 1)
	go func() {
		_, err := svc.StopASRStream()
		firstDone <- err
	}()
	<-stopSeen

	// stopping 期间迟到帧与二次 StopASRStream 必须安全报错不死锁
	if err := svc.PushASRStreamChunk(base64.StdEncoding.EncodeToString([]byte{0, 0})); err == nil {
		t.Fatal("expected late PushASRStreamChunk during stopping to fail")
	}
	if _, err := svc.StopASRStream(); err == nil {
		t.Fatal("expected duplicate StopASRStream to fail safely")
	}

	close(releaseStop)
	if err := <-firstDone; err != nil {
		t.Fatalf("first StopASRStream failed: %v", err)
	}
}

func TestASRStreamSubprocessCrashEmitsErrorAndCleansSlot(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	var mu sync.Mutex
	var events []ASREvent

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		_, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		onLine("stderr", "Traceback: boom crash")
		return errors.New("exit status 1")
	}
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, func(ev ASREvent) {
		mu.Lock()
		events = append(events, ev)
		mu.Unlock()
	}); err != nil {
		t.Fatalf("StartASRStream failed: %v", err)
	}

	deadline := time.Now().Add(2 * time.Second)
	sawErr := false
	for time.Now().Before(deadline) {
		mu.Lock()
		for _, ev := range events {
			if ev.Event == "error" {
				sawErr = true
			}
		}
		mu.Unlock()
		svc.mu.Lock()
		active := svc.asrActive
		svc.mu.Unlock()
		if sawErr && !active {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !sawErr {
		t.Fatalf("expected error event on crash, got %+v", events)
	}
	if err := svc.PushASRStreamChunk(base64.StdEncoding.EncodeToString([]byte{0, 0})); err == nil {
		t.Fatal("expected push after crash to fail")
	}

	// 清理后应可立刻开启新会话
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		_, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		<-ctx.Done()
		return ctx.Err()
	}
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, nil); err != nil {
		t.Fatalf("expected restart after crash to succeed, got %v", err)
	}
	svc.StopAll()
}

func TestASRStreamStopASRBeforeReadyCancelsCleanly(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	canceled := make(chan struct{})
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		r, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		go func() {
			<-ctx.Done()
			close(canceled)
			_ = r.Close()
		}()
		_, _ = io.Copy(io.Discard, r)
		return ctx.Err()
	}
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, nil); err != nil {
		t.Fatal(err)
	}
	svc.StopASR()
	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("expected StopASR before ready to cancel subprocess")
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		svc.mu.Lock()
		active := svc.asrActive
		svc.mu.Unlock()
		if !active {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("expected asrActive to clear after StopASR")
}

func TestASRStreamWindowsMLXRejected(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	svc.goos = "windows"
	if err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineQwen3ASR, ModelID: "m-mlx"}, nil); err == nil || !strings.Contains(err.Error(), "macOS") {
		t.Fatalf("expected Windows mlx rejection, got %v", err)
	}
}

func TestASRStreamCrashReleasesSlotBeforeErrorEvent(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	errCh := make(chan bool, 1)

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		_, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		return errors.New("boom crash")
	}
	err := svc.StartASRStream(context.Background(), ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, func(ev ASREvent) {
		if ev.Event == "error" {
			svc.mu.Lock()
			active := svc.asrActive
			svc.mu.Unlock()
			errCh <- active
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case stillActive := <-errCh:
		if stillActive {
			t.Fatal("s.asrActive must already be false when error event is delivered")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for error event")
	}
}

func TestASRStreamCanceledContextBeforeMarkStartedReturnsError(t *testing.T) {
	svc, _, _ := setupASRStreamTestSvc(t)
	ctx, cancel := context.WithCancel(context.Background())

	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		cancel()
		// 模拟 Start 过程中已被取消后仍调用 OnStdin
		_, w := io.Pipe()
		if spec.OnStdin != nil {
			spec.OnStdin(w)
		}
		return ctx.Err()
	}
	err := svc.StartASRStream(ctx, ASRStreamRequest{Engine: EngineFasterWhisper, Model: "tiny"}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled when canceled before start completed, got %v", err)
	}
}
