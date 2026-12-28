package server

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"mlx-workbench/internal/db"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

func TestNewAuthProxy_AuthAndCORS(t *testing.T) {
	var upstreamHits atomic.Int32
	var seenUpstreamAuth atomic.Value
	seenUpstreamAuth.Store("")
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		seenUpstreamAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer upstream.Close()

	proxy := httptest.NewServer(NewAuthProxy(upstream.URL, "secret-key-123"))
	defer proxy.Close()

	// OPTIONS 预检即使在启用 apiKey 时也必须放行并返回 CORS 头。
	optReq, err := http.NewRequest(http.MethodOptions, proxy.URL+"/v1/chat/completions", nil)
	if err != nil {
		t.Fatal(err)
	}
	optResp, err := http.DefaultClient.Do(optReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = optResp.Body.Close()
	if optResp.StatusCode != http.StatusNoContent && optResp.StatusCode != http.StatusOK {
		t.Fatalf("OPTIONS status = %d, want 204 or 200", optResp.StatusCode)
	}
	assertCORSHeaders(t, optResp.Header)
	if upstreamHits.Load() != 0 {
		t.Fatalf("OPTIONS preflight should not hit upstream, hits = %d", upstreamHits.Load())
	}

	// 缺失 / 格式错误 / 错误密钥都应返回 401 + OpenAI 风格 JSON。
	cases := []struct {
		name   string
		header string
	}{
		{name: "missing", header: ""},
		{name: "basic_scheme", header: "Basic c2VjcmV0"},
		{name: "bearer_empty", header: "Bearer "},
		{name: "wrong_key", header: "Bearer wrong-key"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, err := http.NewRequest(http.MethodGet, proxy.URL+"/v1/models", nil)
			if err != nil {
				t.Fatal(err)
			}
			if tc.header != "" {
				req.Header.Set("Authorization", tc.header)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusUnauthorized {
				t.Fatalf("status = %d, want 401", resp.StatusCode)
			}
			assertCORSHeaders(t, resp.Header)

			var payload struct {
				Error struct {
					Message string `json:"message"`
					Type    string `json:"type"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
				t.Fatalf("decode 401 body failed: %v", err)
			}
			if payload.Error.Code != "invalid_api_key" || payload.Error.Type != "authentication_error" {
				t.Fatalf("unexpected error payload: %+v", payload)
			}
		})
	}
	if upstreamHits.Load() != 0 {
		t.Fatalf("unauthorized requests should not reach upstream, hits = %d", upstreamHits.Load())
	}

	// 正确 token 正常透传。
	okReq, err := http.NewRequest(http.MethodGet, proxy.URL+"/v1/models", nil)
	if err != nil {
		t.Fatal(err)
	}
	okReq.Header.Set("Authorization", "Bearer secret-key-123")
	okResp, err := http.DefaultClient.Do(okReq)
	if err != nil {
		t.Fatal(err)
	}
	defer okResp.Body.Close()
	if okResp.StatusCode != http.StatusOK {
		t.Fatalf("valid key status = %d, want 200", okResp.StatusCode)
	}
	assertCORSHeaders(t, okResp.Header)
	if upstreamHits.Load() != 1 {
		t.Fatalf("upstreamHits = %d, want 1", upstreamHits.Load())
	}
	if gotAuth := seenUpstreamAuth.Load().(string); gotAuth != "" {
		t.Fatalf("expected proxy to strip Authorization before forwarding upstream, got %q", gotAuth)
	}
}

func TestNewAuthProxy_NoAPIKeyAllowsAnonymous(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"data":[]}`)
	}))
	defer upstream.Close()

	proxy := httptest.NewServer(NewAuthProxy(upstream.URL, ""))
	defer proxy.Close()

	resp, err := http.Get(proxy.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	assertCORSHeaders(t, resp.Header)
}

func TestNewAuthProxy_SSEFlushingAndUpstreamCancel(t *testing.T) {
	releaseChunk2 := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Error("upstream ResponseWriter is not http.Flusher")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		_, _ = fmt.Fprint(w, "data: {\"chunk\":1}\n\n")
		flusher.Flush()

		<-releaseChunk2
		_, _ = fmt.Fprint(w, "data: {\"chunk\":2}\n\n")
		flusher.Flush()
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	proxy := httptest.NewServer(NewAuthProxy(upstream.URL, "tok-stream"))
	defer proxy.Close()

	req, err := http.NewRequest(http.MethodPost, proxy.URL+"/v1/chat/completions", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer tok-stream")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	reader := bufio.NewReader(resp.Body)
	firstLineCh := make(chan string, 1)
	go func() {
		line, err := reader.ReadString('\n')
		if err != nil {
			firstLineCh <- "ERR:" + err.Error()
			return
		}
		firstLineCh <- line
	}()

	// 必须在 releaseChunk2 之前立刻收到第一块（证明 FlushInterval: -1 生效）。
	select {
	case line := <-firstLineCh:
		if !strings.Contains(line, `"chunk":1`) {
			t.Fatalf("unexpected first SSE line: %q", line)
		}
	case <-time.After(1 * time.Second):
		close(releaseChunk2)
		t.Fatal("timed out waiting for flushed first SSE chunk")
	}

	close(releaseChunk2)
	rest, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rest), `"chunk":2`) || !strings.Contains(string(rest), "[DONE]") {
		t.Fatalf("missing remaining SSE chunks: %q", string(rest))
	}

	// 验证客户端取消后，上游 handler 的 r.Context().Done() 立刻触发。
	upstreamStarted := make(chan struct{})
	upstreamCanceled := make(chan struct{})
	cancelUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"chunk\":\"start\"}\n\n")
		flusher.Flush()
		close(upstreamStarted)
		<-r.Context().Done()
		close(upstreamCanceled)
	}))
	defer cancelUpstream.Close()

	cancelProxy := httptest.NewServer(NewAuthProxy(cancelUpstream.URL, "tok-cancel"))
	defer cancelProxy.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cReq, err := http.NewRequestWithContext(ctx, http.MethodPost, cancelProxy.URL+"/v1/chat/completions", nil)
	if err != nil {
		t.Fatal(err)
	}
	cReq.Header.Set("Authorization", "Bearer tok-cancel")
	cResp, err := http.DefaultClient.Do(cReq)
	if err != nil {
		t.Fatal(err)
	}
	<-upstreamStarted
	cancel()
	_ = cResp.Body.Close()

	select {
	case <-upstreamCanceled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream request context was not canceled after client disconnect")
	}
}

func TestNewAuthProxy_UnreachableUpstreamReturns502JSON(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadAddr := ln.Addr().String()
	_ = ln.Close()

	proxy := httptest.NewServer(NewAuthProxy("http://"+deadAddr, ""))
	defer proxy.Close()

	resp, err := http.Get(proxy.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502", resp.StatusCode)
	}
	assertCORSHeaders(t, resp.Header)
	body, _ := io.ReadAll(resp.Body)
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("502 body is not valid JSON (%q): %v", string(body), err)
	}
	if _, ok := payload["error"]; !ok {
		t.Fatalf("502 JSON missing error field: %v", payload)
	}
}

func TestServiceStart_PortInUseAndZeroPort(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, "/tmp/test-model", "org/test-model")
	tm := task.NewManager(nil)
	svc := NewService(nil, database, tm, nil)

	var backendCalls atomic.Int32
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		backendCalls.Add(1)
		return nil, errors.New("should not be called")
	}

	// Port == 0 必须立即失败。
	err := svc.Start(context.Background(), ServerConfig{
		ModelID: modelID,
		Host:    "127.0.0.1",
		Port:    0,
	})
	if err == nil {
		t.Fatal("expected error for port 0, got nil")
	}

	// 预先占用一个端口，确认 Start 立即返回 port_in_use 中文错误且不拉起后端。
	occupied, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer occupied.Close()
	port := occupied.Addr().(*net.TCPAddr).Port

	err = svc.Start(context.Background(), ServerConfig{
		ModelID: modelID,
		Host:    "127.0.0.1",
		Port:    port,
	})
	if err == nil {
		t.Fatal("expected port_in_use error, got nil")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if appErr.Code != errorsx.CodePortInUse {
		t.Fatalf("appErr.Code = %q, want %q", appErr.Code, errorsx.CodePortInUse)
	}
	if !strings.Contains(appErr.UserMessage, "端口") {
		t.Fatalf("expected Chinese port message, got %q", appErr.UserMessage)
	}
	if backendCalls.Load() != 0 {
		t.Fatalf("backend should not be spawned on port conflict, calls = %d", backendCalls.Load())
	}
	if tm.Active() != nil {
		t.Fatalf("heavy task lock should not remain held on port conflict: %+v", tm.Active())
	}
}

func TestServiceLifecycle_StartChatStreamStopAndSnippets(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, "/tmp/qwen-model", "Qwen/Qwen2.5-3B-Instruct")

	// 准备非 final checkpoint 目录以验证 StageCheckpointDir 集成与清理。
	adapterDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(adapterDir, "adapter_config.json"), []byte(`{"lora_parameters":{"rank":8}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(adapterDir, "0000100_adapters.safetensors"), []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	adapterID := seedTestAdapter(t, database, "my-lora", modelID, adapterDir, "0000100_adapters.safetensors")

	var mu sync.Mutex
	var reqBodies []string
	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"data":[{"id":"default"}]}`)
		case "/v1/chat/completions":
			bodyBytes, _ := io.ReadAll(r.Body)
			mu.Lock()
			reqBodies = append(reqBodies, string(bodyBytes))
			mu.Unlock()
			flusher := w.(http.Flusher)
			w.Header().Set("Content-Type", "text/event-stream")
			chunks := []string{
				`data: {"choices":[{"delta":{"content":"<think>先想"}}]}`,
				`data: {"choices":[{"delta":{"content":"一下</think>\n\n你好"}}]}`,
				`data: {"choices":[{"delta":{"content":"，世界！"}}]}`,
				`data: {"choices":[],"usage":{"completion_tokens":12}}`,
				`data: [DONE]`,
			}
			for _, c := range chunks {
				_, _ = fmt.Fprintf(w, "%s\n\n", c)
				flusher.Flush()
				time.Sleep(5 * time.Millisecond)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer fakeBackend.Close()

	tm := task.NewManager(nil)
	svc := NewService(nil, database, tm, nil)

	var statuses []string
	var statusMu sync.Mutex
	svc.SetOnStatus(func(st Status) {
		statusMu.Lock()
		statuses = append(statuses, st.State)
		statusMu.Unlock()
	})

	var stagedDirSeen string
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		stagedDirSeen = adapterPath
		if _, err := os.Stat(filepath.Join(adapterPath, "adapters.safetensors")); err != nil {
			return nil, fmt.Errorf("expected staged adapters.safetensors: %w", err)
		}
		done := make(chan error, 1)
		bCtx, bCancel := context.WithCancel(ctx)
		go func() {
			<-bCtx.Done()
			done <- bCtx.Err()
		}()
		return &backendHandle{
			baseURL: fakeBackend.URL,
			pid:     4321,
			done:    done,
			cancel:  bCancel,
		}, nil
	}

	port := pickFreePort(t)
	err := svc.Start(context.Background(), ServerConfig{
		ModelID:          modelID,
		AdapterID:        adapterID,
		Checkpoint:       "0000100_adapters.safetensors",
		Host:             "127.0.0.1",
		Port:             port,
		APIKey:           "sk-local-test-secret",
		DefaultTemp:      0.6,
		DefaultTopP:      0.9,
		DefaultMaxTokens: 256,
	})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	st := svc.GetStatus()
	if !st.Running || st.State != StateRunning || !st.HasAPIKey || st.Port != port || st.PID != 4321 {
		t.Fatalf("unexpected running status: %+v", st)
	}
	if tm.Active() == nil || tm.Active().Kind != task.KindServe {
		t.Fatalf("expected active KindServe task, got %+v", tm.Active())
	}

	// 验证 Snippets 包含 curl 与 Python 示例且不泄露真实 API Key。
	snips := svc.Snippets()
	if !strings.Contains(snips.Curl, fmt.Sprintf("127.0.0.1:%d/v1/chat/completions", port)) {
		t.Fatalf("curl snippet missing endpoint: %s", snips.Curl)
	}
	if !strings.Contains(snips.Python, "OpenAI(") {
		t.Fatalf("python snippet missing OpenAI SDK: %s", snips.Python)
	}
	if strings.Contains(snips.Curl, "sk-local-test-secret") || strings.Contains(snips.Python, "sk-local-test-secret") {
		t.Fatal("snippets must not expose the real API key")
	}

	// 验证未带 Key 请求代理被拒绝。
	noAuthResp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/v1/models", port))
	if err != nil {
		t.Fatal(err)
	}
	_ = noAuthResp.Body.Close()
	if noAuthResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauth proxy status = %d, want 401", noAuthResp.StatusCode)
	}

	// 创建会话并流式聊天。
	sess, err := svc.CreateSession("测试对话", "你是助手", st.ModelLabel)
	if err != nil {
		t.Fatal(err)
	}
	var deltas []ChatDelta
	assistantMsg, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "打个招呼",
	}, func(d ChatDelta) {
		deltas = append(deltas, d)
	})
	if err != nil {
		t.Fatalf("SendChatStream failed: %v", err)
	}
	if len(deltas) == 0 {
		t.Fatal("expected streaming deltas")
	}
	if assistantMsg.Reasoning != "先想一下" {
		t.Fatalf("assistant reasoning = %q, want %q", assistantMsg.Reasoning, "先想一下")
	}
	if assistantMsg.Content != "你好，世界！" {
		t.Fatalf("assistant content = %q, want %q", assistantMsg.Content, "你好，世界！")
	}
	if assistantMsg.TTFTMs < 0 {
		t.Fatalf("unexpected negative ttft_ms: %d", assistantMsg.TTFTMs)
	}
	if assistantMsg.TokPerSec <= 0 {
		t.Fatalf("expected positive tok_per_sec, got %f", assistantMsg.TokPerSec)
	}

	msgs, err := svc.ListMessages(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 2 || msgs[0].Role != "user" || msgs[1].Role != "assistant" {
		t.Fatalf("unexpected persisted messages: %+v", msgs)
	}

	// 第二轮对话应携带 system + 历史消息。
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "继续",
	}, nil); err != nil {
		t.Fatalf("second SendChatStream failed: %v", err)
	}
	mu.Lock()
	secondBody := reqBodies[1]
	mu.Unlock()
	if !strings.Contains(secondBody, `"system"`) || !strings.Contains(secondBody, "打个招呼") || !strings.Contains(secondBody, "你好，世界！") {
		t.Fatalf("second request missing conversation history: %s", secondBody)
	}

	// 显式 temperature: 0.0 必须原样发送到后端，不得被 DefaultTemp(0.6) 覆盖。
	zeroTemp := 0.0
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID:   sess.ID,
		Prompt:      "确定性输出测试",
		Temperature: &zeroTemp,
	}, nil); err != nil {
		t.Fatalf("zero-temp SendChatStream failed: %v", err)
	}
	mu.Lock()
	thirdBody := reqBodies[2]
	mu.Unlock()
	var parsedThird map[string]any
	if err := json.Unmarshal([]byte(thirdBody), &parsedThird); err != nil {
		t.Fatalf("unmarshal third request body: %v (%s)", err, thirdBody)
	}
	gotTemp, hasTemp := parsedThird["temperature"]
	if !hasTemp || gotTemp != 0.0 {
		t.Fatalf("expected explicit temperature=0 in payload, got hasTemp=%v val=%v body=%s", hasTemp, gotTemp, thirdBody)
	}

	// 停止服务后验证状态、重任务锁释放与临时 checkpoint 目录已清理。
	if err := svc.Stop(); err != nil {
		t.Fatalf("Stop failed: %v", err)
	}
	if stAfter := svc.GetStatus(); stAfter.Running || stAfter.State != StateStopped {
		t.Fatalf("unexpected stopped status: %+v", stAfter)
	}
	if tm.Active() != nil {
		t.Fatalf("expected heavy lock released after Stop, got %+v", tm.Active())
	}
	if stagedDirSeen != "" && stagedDirSeen != adapterDir {
		if _, err := os.Stat(stagedDirSeen); !os.IsNotExist(err) {
			t.Fatalf("expected staged checkpoint dir %q to be cleaned up", stagedDirSeen)
		}
	}

	statusMu.Lock()
	joined := strings.Join(statuses, ",")
	statusMu.Unlock()
	if !strings.Contains(joined, StateStarting) || !strings.Contains(joined, StateRunning) || !strings.Contains(joined, StateStopped) {
		t.Fatalf("unexpected status transitions: %s", joined)
	}
}

func TestServiceStopChatCancelsActiveStream(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, "/tmp/slow-model", "org/slow-model")

	streamStarted := make(chan struct{})
	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_, _ = io.WriteString(w, `{"data":[]}`)
			return
		}
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"一半\"}}]}\n\n")
		flusher.Flush()
		close(streamStarted)
		<-r.Context().Done()
	}))
	defer fakeBackend.Close()

	svc := NewService(nil, database, task.NewManager(nil), nil)
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		done := make(chan error, 1)
		bCtx, bCancel := context.WithCancel(ctx)
		go func() {
			<-bCtx.Done()
			done <- bCtx.Err()
		}()
		return &backendHandle{baseURL: fakeBackend.URL, done: done, cancel: bCancel}, nil
	}

	port := pickFreePort(t)
	if err := svc.Start(context.Background(), ServerConfig{ModelID: modelID, Host: "127.0.0.1", Port: port}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = svc.Stop() }()

	sess, err := svc.CreateSession("中断测试", "", "org/slow-model")
	if err != nil {
		t.Fatal(err)
	}

	errCh := make(chan error, 1)
	go func() {
		_, err := svc.SendChatStream(context.Background(), ChatRequest{
			SessionID: sess.ID,
			Prompt:    "说一段很长的话",
		}, nil)
		errCh <- err
	}()

	<-streamStarted
	time.Sleep(30 * time.Millisecond)
	svc.StopChat()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("SendChatStream did not return after StopChat")
	}
}

func TestService_BackendCrashAndTaskStopActive(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, "/tmp/crash-model", "org/crash-model")

	// 场景 1：后端启动期间异常退出（如模拟端口/依赖错误），应翻译为中文错误并释放重任务锁。
	tm := task.NewManager(nil)
	svc := NewService(nil, database, tm, nil)
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		tail := newLineTail(10)
		tail.Append("No module named 'transformers'")
		done := make(chan error, 1)
		done <- errors.New("exit status 1")
		return &backendHandle{
			baseURL: "http://127.0.0.1:1",
			done:    done,
			cancel:  func() {},
			tail:    tail,
		}, nil
	}

	port := pickFreePort(t)
	err := svc.Start(context.Background(), ServerConfig{ModelID: modelID, Host: "127.0.0.1", Port: port})
	if err == nil {
		t.Fatal("expected error when backend crashes during startup")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || appErr.Code != errorsx.CodeMissingDependency {
		t.Fatalf("expected CodeMissingDependency AppError, got %T: %v", err, err)
	}
	if tm.Active() != nil {
		t.Fatalf("expected heavy lock released on startup crash, got %+v", tm.Active())
	}
	if st := svc.GetStatus(); st.State != StateFailed || st.Running {
		t.Fatalf("expected StateFailed after crash, got %+v", st)
	}

	// 场景 2：运行中通过 task.Manager.StopActive 停止服务，应正常切回 stopped 并释放锁。
	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"data":[]}`)
	}))
	defer fakeBackend.Close()

	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		done := make(chan error, 1)
		bCtx, bCancel := context.WithCancel(ctx)
		go func() {
			<-bCtx.Done()
			done <- bCtx.Err()
		}()
		return &backendHandle{baseURL: fakeBackend.URL, done: done, cancel: bCancel}, nil
	}

	port2 := pickFreePort(t)
	if err := svc.Start(context.Background(), ServerConfig{ModelID: modelID, Host: "127.0.0.1", Port: port2}); err != nil {
		t.Fatalf("second Start failed: %v", err)
	}
	if err := tm.StopActive(5 * time.Second); err != nil {
		t.Fatalf("StopActive failed: %v", err)
	}
	if st := svc.GetStatus(); st.State != StateStopped || st.Running {
		t.Fatalf("expected StateStopped after StopActive, got %+v", st)
	}
	if tm.Active() != nil {
		t.Fatalf("expected heavy lock released after StopActive, got %+v", tm.Active())
	}
}

func assertCORSHeaders(t *testing.T, h http.Header) {
	t.Helper()
	if vals := h.Values("Access-Control-Allow-Origin"); len(vals) != 1 || vals[0] != "*" {
		t.Fatalf("expected single Access-Control-Allow-Origin: *, got %#v", vals)
	}
	if vals := h.Values("Access-Control-Allow-Headers"); len(vals) != 1 || !strings.Contains(vals[0], "Authorization") {
		t.Fatalf("expected single Access-Control-Allow-Headers containing Authorization, got %#v", vals)
	}
	if vals := h.Values("Access-Control-Allow-Methods"); len(vals) != 1 || !strings.Contains(vals[0], "OPTIONS") {
		t.Fatalf("expected single Access-Control-Allow-Methods containing OPTIONS, got %#v", vals)
	}
}

func openTestDB(t *testing.T) *db.DB {
	t.Helper()
	database, err := db.Open(filepath.Join(t.TempDir(), "test.db"))
	if err != nil {
		t.Fatalf("open test db: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })
	return database
}

func seedTestModel(t *testing.T, database *db.DB, localPath, repoID string) string {
	t.Helper()
	id := newID()
	_, err := database.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, 'qwen2', 4, 1024, 'local', ?)`,
		id, repoID, localPath, time.Now().UnixMilli(),
	)
	if err != nil {
		t.Fatalf("seed model: %v", err)
	}
	return id
}

func seedTestAdapter(t *testing.T, database *db.DB, name, modelID, adapterPath, bestCkpt string) string {
	t.Helper()
	id := newID()
	_, err := database.SQL().Exec(
		`INSERT INTO adapters (id, name, base_model_id, adapter_path, best_checkpoint, created_at)
		 VALUES (?, ?, ?, ?, ?, ?)`,
		id, name, modelID, adapterPath, bestCkpt, time.Now().UnixMilli(),
	)
	if err != nil {
		t.Fatalf("seed adapter: %v", err)
	}
	return id
}

func TestNewAuthProxyWithDefaultModel_RewritesChatModel(t *testing.T) {
	var mu sync.Mutex
	var seen []struct {
		path string
		body string
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		seen = append(seen, struct {
			path string
			body string
		}{path: r.URL.Path, body: string(raw)})
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer upstream.Close()

	proxy := httptest.NewServer(NewAuthProxyWithDefaultModel(upstream.URL, "tok", "default_model"))
	defer proxy.Close()

	// POST /v1/chat/completions 必须将仓库名 model 改写为 default_model，保留其余字段。
	chatBody := `{"model":"mlx-community/Qwen2.5-3B-Instruct-4bit","messages":[{"role":"user","content":"你好"}],"stream":true}`
	req, err := http.NewRequest(http.MethodPost, proxy.URL+"/v1/chat/completions", strings.NewReader(chatBody))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer tok")
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat status = %d, want 200", resp.StatusCode)
	}

	// POST /v1/completions 同样改写。
	compBody := `{"model":"mlx-community/Qwen2.5-3B-Instruct-4bit","prompt":"hi"}`
	req2, err := http.NewRequest(http.MethodPost, proxy.URL+"/v1/completions", strings.NewReader(compBody))
	if err != nil {
		t.Fatal(err)
	}
	req2.Header.Set("Authorization", "Bearer tok")
	req2.Header.Set("Content-Type", "application/json")
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp2.Body.Close()

	// 非法 JSON 不应 panic，原样透传。
	req3, err := http.NewRequest(http.MethodPost, proxy.URL+"/v1/chat/completions", strings.NewReader(`{not-json`))
	if err != nil {
		t.Fatal(err)
	}
	req3.Header.Set("Authorization", "Bearer tok")
	req3.Header.Set("Content-Type", "application/json")
	resp3, err := http.DefaultClient.Do(req3)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp3.Body.Close()

	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 3 {
		t.Fatalf("seen = %d, want 3", len(seen))
	}
	var gotChat map[string]any
	if err := json.Unmarshal([]byte(seen[0].body), &gotChat); err != nil {
		t.Fatalf("unmarshal forwarded chat body: %v (%s)", err, seen[0].body)
	}
	if gotChat["model"] != "default_model" {
		t.Fatalf("forwarded chat model = %v, want default_model", gotChat["model"])
	}
	if gotChat["stream"] != true {
		t.Fatalf("forwarded stream field lost: %+v", gotChat)
	}
	var gotComp map[string]any
	if err := json.Unmarshal([]byte(seen[1].body), &gotComp); err != nil {
		t.Fatalf("unmarshal forwarded completions body: %v (%s)", err, seen[1].body)
	}
	if gotComp["model"] != "default_model" {
		t.Fatalf("forwarded completions model = %v, want default_model", gotComp["model"])
	}
	if seen[2].body != `{not-json` {
		t.Fatalf("invalid json body mutated: %q", seen[2].body)
	}
}

func TestWithOfflineEnv_ForcesHFHubOffline(t *testing.T) {
	got := withOfflineEnv([]string{"HF_ENDPOINT=https://hf-mirror.com", "HF_HUB_OFFLINE=0", "FOO=bar"})
	var offlineCount int
	var hasOfflineOne, hasEndpoint bool
	for _, entry := range got {
		if entry == "HF_ENDPOINT=https://hf-mirror.com" {
			hasEndpoint = true
		}
		if strings.HasPrefix(entry, "HF_HUB_OFFLINE=") {
			offlineCount++
			if entry == "HF_HUB_OFFLINE=1" {
				hasOfflineOne = true
			}
		}
	}
	if offlineCount != 1 || !hasOfflineOne || !hasEndpoint {
		t.Fatalf("unexpected offline env: %v", got)
	}
}

func TestServiceStart_MLXBackendRewritesModelAndUsesOfflineEnv(t *testing.T) {
	database := openTestDB(t)
	modelDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), []byte(`{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	modelID := seedTestModel(t, database, modelDir, "mlx-community/Qwen2.5-3B-Instruct-4bit")

	var gotModel string
	var gotMu sync.Mutex
	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = io.WriteString(w, `{"data":[{"id":"default_model"}]}`)
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			var payload map[string]any
			_ = json.Unmarshal(raw, &payload)
			gotMu.Lock()
			gotModel, _ = payload["model"].(string)
			gotMu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n\ndata: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer fakeBackend.Close()

	svc := NewService(nil, database, task.NewManager(nil), nil)
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(string, string)) (*backendHandle, error) {
		done := make(chan error, 1)
		bCtx, bCancel := context.WithCancel(ctx)
		go func() {
			<-bCtx.Done()
			done <- bCtx.Err()
		}()
		return &backendHandle{
			baseURL:      fakeBackend.URL,
			defaultModel: "default_model",
			done:         done,
			cancel:       bCancel,
		}, nil
	}

	port := pickFreePort(t)
	if err := svc.Start(context.Background(), ServerConfig{ModelID: modelID, Host: "127.0.0.1", Port: port}); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	defer func() { _ = svc.Stop() }()

	sess, err := svc.CreateSession("offline-test", "", "mlx-community/Qwen2.5-3B-Instruct-4bit")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{SessionID: sess.ID, Prompt: "hi"}, nil); err != nil {
		t.Fatalf("SendChatStream failed: %v", err)
	}
	gotMu.Lock()
	modelSeen := gotModel
	gotMu.Unlock()
	if modelSeen != "default_model" {
		t.Fatalf("upstream received model=%q, want %q", modelSeen, "default_model")
	}
}

func pickFreePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}
