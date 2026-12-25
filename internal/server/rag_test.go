package server

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"

	"mlx-workbench/internal/task"
)

type capturedChatPayload struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

func startFakeChatService(t *testing.T) (*Service, *task.Manager, string, func() []capturedChatPayload) {
	t.Helper()
	database := openTestDB(t)
	modelID := seedTestModel(t, database, "/tmp/rag-model", "org/rag-model")

	var mu sync.Mutex
	var payloads []capturedChatPayload
	fakeBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"data":[{"id":"default"}]}`)
		case "/v1/chat/completions":
			bodyBytes, _ := io.ReadAll(r.Body)
			var p capturedChatPayload
			if err := json.Unmarshal(bodyBytes, &p); err != nil {
				t.Errorf("unmarshal upstream body: %v", err)
			}
			mu.Lock()
			payloads = append(payloads, p)
			mu.Unlock()

			flusher := w.(http.Flusher)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"根据资料，答案是 42。\"}}]}\n\n")
			flusher.Flush()
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			flusher.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(fakeBackend.Close)

	tm := task.NewManager(nil)
	svc := NewService(nil, database, tm, nil)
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
	if err := svc.Start(context.Background(), ServerConfig{
		ModelID: modelID,
		Host:    "127.0.0.1",
		Port:    port,
	}); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	t.Cleanup(func() { _ = svc.Stop() })

	getPayloads := func() []capturedChatPayload {
		mu.Lock()
		defer mu.Unlock()
		out := make([]capturedChatPayload, len(payloads))
		copy(out, payloads)
		return out
	}
	return svc, tm, modelID, getPayloads
}

func TestServiceSendChatStream_RAGWithCitations(t *testing.T) {
	svc, _, _, getPayloads := startFakeChatService(t)
	sess, err := svc.CreateSession("RAG 测试", "你是严谨的本地助手。", "org/rag-model")
	if err != nil {
		t.Fatal(err)
	}

	wantCitations := []Citation{
		{
			DocID:      "d1",
			DocName:    "产品手册.md",
			ChunkID:    "c1",
			ChunkIndex: 1,
			Content:    "知识库默认切片长度为 500，重叠为 80。",
			Score:      0.91,
			Mode:       "hybrid",
		},
	}

	var gotKBID, gotQuery string
	var gotTopK int
	svc.SetKBRetriever(func(ctx context.Context, kbID, query string, topK int) ([]Citation, error) {
		gotKBID = kbID
		gotQuery = query
		gotTopK = topK
		return wantCitations, nil
	})

	assistantMsg, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "默认切片参数是多少？",
		KBID:      "  kb-001  ",
	}, nil)
	if err != nil {
		t.Fatalf("SendChatStream failed: %v", err)
	}
	if gotKBID != "kb-001" || gotQuery != "默认切片参数是多少？" || gotTopK != 4 {
		t.Fatalf("unexpected retriever args: kbID=%q query=%q topK=%d", gotKBID, gotQuery, gotTopK)
	}
	if !reflect.DeepEqual(assistantMsg.Citations, wantCitations) {
		t.Fatalf("returned assistant citations mismatch: got %+v, want %+v", assistantMsg.Citations, wantCitations)
	}

	payloads := getPayloads()
	if len(payloads) != 1 || len(payloads[0].Messages) != 2 {
		t.Fatalf("unexpected upstream payload count/messages: %+v", payloads)
	}
	sysMsg := payloads[0].Messages[0]
	userMsg := payloads[0].Messages[1]
	if sysMsg.Role != "system" {
		t.Fatalf("expected system role first, got %q", sysMsg.Role)
	}
	if !strings.Contains(sysMsg.Content, "你是严谨的本地助手。") ||
		!strings.Contains(sysMsg.Content, "知识库参考资料") ||
		!strings.Contains(sysMsg.Content, "[1] 文档：产品手册.md") ||
		!strings.Contains(sysMsg.Content, "知识库默认切片长度为 500，重叠为 80。") {
		t.Fatalf("upstream system prompt missing grounded context: %q", sysMsg.Content)
	}
	if userMsg.Role != "user" || userMsg.Content != "默认切片参数是多少？" {
		t.Fatalf("upstream user message mutated: %+v", userMsg)
	}

	// 验证数据库未篡改 user 原文与会话 system_prompt，且 assistant 持久化了引用。
	storedSess, err := svc.getSession(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if storedSess.SystemPrompt != "你是严谨的本地助手。" {
		t.Fatalf("session system_prompt mutated: %q", storedSess.SystemPrompt)
	}
	msgs, err := svc.ListMessages(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 2 {
		t.Fatalf("len(msgs) = %d, want 2", len(msgs))
	}
	if msgs[0].Content != "默认切片参数是多少？" {
		t.Fatalf("persisted user message mutated: %q", msgs[0].Content)
	}
	if !reflect.DeepEqual(msgs[1].Citations, wantCitations) {
		t.Fatalf("persisted assistant citations mismatch: got %+v, want %+v", msgs[1].Citations, wantCitations)
	}

	// 验证显式 KBTopK 透传。
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "再来一次",
		KBID:      "kb-001",
		KBTopK:    6,
	}, nil); err != nil {
		t.Fatalf("second SendChatStream failed: %v", err)
	}
	if gotTopK != 6 {
		t.Fatalf("expected explicit topK=6, got %d", gotTopK)
	}
}

func TestServiceSendChatStream_RAGWithoutCitationsNoNoise(t *testing.T) {
	svc, _, _, getPayloads := startFakeChatService(t)
	sess, err := svc.CreateSession("无命中测试", "原始系统提示。", "org/rag-model")
	if err != nil {
		t.Fatal(err)
	}
	svc.SetKBRetriever(func(ctx context.Context, kbID, query string, topK int) ([]Citation, error) {
		return nil, nil
	})

	assistantMsg, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "无关问题",
		KBID:      "kb-empty",
	}, nil)
	if err != nil {
		t.Fatalf("SendChatStream failed: %v", err)
	}
	if len(assistantMsg.Citations) != 0 {
		t.Fatalf("expected empty citations, got %+v", assistantMsg.Citations)
	}

	payloads := getPayloads()
	if len(payloads) != 1 || payloads[0].Messages[0].Content != "原始系统提示。" {
		t.Fatalf("expected unchanged system prompt with no citations, got %+v", payloads)
	}

	var raw sql.NullString
	if err := svc.db.SQL().QueryRow(`SELECT citations_json FROM chat_messages WHERE id = ?`, assistantMsg.ID).Scan(&raw); err != nil {
		t.Fatal(err)
	}
	if raw.Valid {
		t.Fatalf("expected NULL citations_json when no citations returned, got %q", raw.String)
	}
}

func TestServiceSendChatStream_RAGRetrieverErrorDegrades(t *testing.T) {
	svc, tm, _, getPayloads := startFakeChatService(t)
	sess, err := svc.CreateSession("降级测试", "正常助手。", "org/rag-model")
	if err != nil {
		t.Fatal(err)
	}
	svc.SetKBRetriever(func(ctx context.Context, kbID, query string, topK int) ([]Citation, error) {
		return nil, errors.New("vector index unavailable")
	})

	assistantMsg, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "检索异常时还能聊天吗？",
		KBID:      "kb-broken",
	}, nil)
	if err != nil {
		t.Fatalf("expected smooth degradation on retriever error, got %v", err)
	}
	if len(assistantMsg.Citations) != 0 {
		t.Fatalf("expected no citations on retriever error, got %+v", assistantMsg.Citations)
	}
	payloads := getPayloads()
	if len(payloads) != 1 || payloads[0].Messages[0].Content != "正常助手。" {
		t.Fatalf("expected unchanged system prompt on retriever error, got %+v", payloads)
	}

	active := tm.Active()
	if active == nil {
		t.Fatal("expected active serve task")
	}
	logs := tm.Logs(active.ID)
	foundWarn := false
	for _, entry := range logs {
		if strings.Contains(entry.Line, "vector index unavailable") {
			foundWarn = true
			break
		}
	}
	if !foundWarn {
		t.Fatalf("expected warning log containing retriever error, logs=%+v", logs)
	}
}

func TestServiceSendChatStream_RAGRetrieverCanceled(t *testing.T) {
	svc, _, _, getPayloads := startFakeChatService(t)
	sess, err := svc.CreateSession("取消测试", "", "org/rag-model")
	if err != nil {
		t.Fatal(err)
	}
	svc.SetKBRetriever(func(ctx context.Context, kbID, query string, topK int) ([]Citation, error) {
		return nil, context.Canceled
	})

	_, err = svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "应被取消",
		KBID:      "kb-cancel",
	}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if len(getPayloads()) != 0 {
		t.Fatalf("upstream should not be called when retrieval is canceled")
	}
	msgs, err := svc.ListMessages(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 0 {
		t.Fatalf("expected no dangling user message when retrieval canceled, got %+v", msgs)
	}
}

func TestServiceSendChatStream_SystemPromptSetUpdatesAndClears(t *testing.T) {
	svc, _, _, getPayloads := startFakeChatService(t)
	sess, err := svc.CreateSession("提示词同步测试", "旧的严谨助手", "org/model")
	if err != nil {
		t.Fatal(err)
	}

	// 1) 显式更新系统提示词（SystemPromptSet=true）应覆盖上游请求并持久化到 SQLite。
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID:       sess.ID,
		Prompt:          "你好",
		SystemPrompt:    "你是弱智吧吧友。",
		SystemPromptSet: true,
	}, nil); err != nil {
		t.Fatalf("SendChatStream update failed: %v", err)
	}
	stored, err := svc.getSession(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if stored.SystemPrompt != "你是弱智吧吧友。" {
		t.Fatalf("expected persisted system_prompt updated, got %q", stored.SystemPrompt)
	}
	payloads := getPayloads()
	if len(payloads) != 1 || len(payloads[0].Messages) == 0 || payloads[0].Messages[0].Role != "system" || payloads[0].Messages[0].Content != "你是弱智吧吧友。" {
		t.Fatalf("expected updated system message sent upstream, got %+v", payloads)
	}

	// 2) 显式清空系统提示词（SystemPromptSet=true 且 SystemPrompt=""）不得回退旧值，且应清空数据库。
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID:       sess.ID,
		Prompt:          "再聊一句",
		SystemPrompt:    "",
		SystemPromptSet: true,
	}, nil); err != nil {
		t.Fatalf("SendChatStream clear failed: %v", err)
	}
	stored, err = svc.getSession(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if stored.SystemPrompt != "" {
		t.Fatalf("expected persisted system_prompt cleared, got %q", stored.SystemPrompt)
	}
	payloads = getPayloads()
	if len(payloads) != 2 {
		t.Fatalf("expected 2 upstream requests, got %d", len(payloads))
	}
	if len(payloads[1].Messages) > 0 && payloads[1].Messages[0].Role == "system" {
		t.Fatalf("expected no system message after explicit clear, got %+v", payloads[1].Messages)
	}
}
