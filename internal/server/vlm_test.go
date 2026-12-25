package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/errorsx"
)

var testPNGBytes, _ = base64.StdEncoding.DecodeString(
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
)

func TestMigration003MultimodalIdempotent(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "app.db")
	d1, err := db.Open(dbPath)
	if err != nil {
		t.Fatalf("first db.Open failed: %v", err)
	}
	var colCount int
	if err := d1.SQL().QueryRow(`SELECT COUNT(*) FROM pragma_table_info('chat_messages') WHERE name = 'attachments_json'`).Scan(&colCount); err != nil {
		t.Fatalf("pragma_table_info failed: %v", err)
	}
	if colCount != 1 {
		t.Fatalf("expected attachments_json column, got count=%d", colCount)
	}
	_ = d1.Close()

	// 第二次打开应保持幂等不报错
	d2, err := db.Open(dbPath)
	if err != nil {
		t.Fatalf("second db.Open failed: %v", err)
	}
	_ = d2.Close()
}

func TestVLMDetectModelAndImageValidation(t *testing.T) {
	tmp := t.TempDir()
	cases := []struct {
		name string
		cfg  string
		want bool
	}{
		{"qwen2_5_vl", `{"model_type":"qwen2_5_vl","architectures":["Qwen2_5_VLForConditionalGeneration"]}`, true},
		{"llava", `{"model_type":"llava","architectures":["LlavaForConditionalGeneration"]}`, true},
		{"gemma3", `{"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"]}`, true},
		{"qwen2_text", `{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"]}`, false},
		{"t5_text", `{"model_type":"t5","architectures":["T5ForConditionalGeneration"]}`, false},
	}
	for _, tc := range cases {
		dir := filepath.Join(tmp, tc.name)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := DetectVLMModel(dir); got != tc.want {
			t.Errorf("DetectVLMModel(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}

	// 魔数与大小校验
	fakePNG := filepath.Join(tmp, "fake.png")
	if err := os.WriteFile(fakePNG, []byte("not-a-real-png"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateAndReadImage(fakePNG); err == nil {
		t.Fatal("expected fake png magic to fail")
	}

	bigPNG := filepath.Join(tmp, "big.png")
	bigBuf := make([]byte, 10*1024*1024+1)
	copy(bigBuf, testPNGBytes[:8])
	if err := os.WriteFile(bigPNG, bigBuf, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateAndReadImage(bigPNG); err == nil || !strings.Contains(err.Error(), "10") {
		t.Fatalf("expected 10 MiB limit error, got %v", err)
	}

	realPNG := filepath.Join(tmp, "real.png")
	if err := os.WriteFile(realPNG, testPNGBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := ValidateAndReadImage(realPNG)
	if err != nil {
		t.Fatalf("expected valid png to pass: %v", err)
	}
	if info.MimeType != "image/png" {
		t.Fatalf("MimeType = %q, want image/png", info.MimeType)
	}
}

func TestVLMHistoryReplayStripAndCleanup(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()

	var capturedBodies []map[string]any
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/chat/completions" {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			capturedBodies = append(capturedBodies, body)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n"))
			return
		}
		http.NotFound(w, r)
	}))
	defer backend.Close()

	svc := NewService(config.NewStore(paths), database, nil, nil)
	svc.SetChatImagesDir(paths.ChatImagesDir)
	svc.proxyBaseURL = backend.URL
	svc.status = Status{Running: true, State: StateRunning, ModelLabel: "qwen-vl", IsVLM: true}

	// 准备 3 张合法图片
	var imgPaths []string
	for i := 0; i < 3; i++ {
		p := filepath.Join(tmp, "img_"+string(rune('0'+i))+".png")
		if err := os.WriteFile(p, testPNGBytes, 0o644); err != nil {
			t.Fatal(err)
		}
		imgPaths = append(imgPaths, p)
	}

	sess, err := svc.CreateSession("VLM 测试", "", "qwen-vl")
	if err != nil {
		t.Fatal(err)
	}

	// 第一轮发 3 张图（VLM 模式）
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID:  sess.ID,
		Prompt:     "看看这三张",
		ImagePaths: imgPaths,
	}, nil); err != nil {
		t.Fatalf("VLM round 1 failed: %v", err)
	}

	msgs, err := svc.ListMessages(sess.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs[0].Attachments) != 3 {
		t.Fatalf("expected 3 persisted attachments, got %d", len(msgs[0].Attachments))
	}

	// ReadChatImageDataURL 拒绝 ../ 越界，允许合法文件名
	if _, err := svc.ReadChatImageDataURL("../settings.json"); err == nil {
		t.Fatal("expected traversal path to be rejected")
	}
	dataURL, err := svc.ReadChatImageDataURL(msgs[0].Attachments[0].FileName)
	if err != nil || !strings.HasPrefix(dataURL, "data:image/png;base64,") {
		t.Fatalf("ReadChatImageDataURL failed: %v, %q", err, dataURL)
	}

	// 第二轮纯文本追问（VLM 模式）：历史仅回放最近 1 轮含图消息且最多 2 张图
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "第二问",
	}, nil); err != nil {
		t.Fatalf("VLM round 2 failed: %v", err)
	}
	round2Msgs := capturedBodies[1]["messages"].([]any)
	histUser := round2Msgs[0].(map[string]any)
	parts, ok := histUser["content"].([]any)
	if !ok {
		t.Fatalf("expected multimodal array in VLM replay, got %T", histUser["content"])
	}
	imgPartCount := 0
	for _, p := range parts {
		if p.(map[string]any)["type"] == "image_url" {
			imgPartCount++
		}
	}
	if imgPartCount != 2 {
		t.Fatalf("expected history replay capped at 2 images, got %d", imgPartCount)
	}

	// 切回纯文本 LLM：新附带图片必须被拦截
	svc.status.IsVLM = false
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID:  sess.ID,
		Prompt:     "再看这张",
		ImagePaths: imgPaths[:1],
	}, nil); err == nil || !strings.Contains(err.Error(), "识图") {
		t.Fatalf("expected plain LLM to reject new image, got %v", err)
	}

	// 切回纯文本 LLM：纯文本追问必须静默剥离历史图片继续对话
	if _, err := svc.SendChatStream(context.Background(), ChatRequest{
		SessionID: sess.ID,
		Prompt:    "纯文本继续",
	}, nil); err != nil {
		t.Fatalf("expected plain LLM follow-up to strip history images and succeed, got %v", err)
	}
	round3Msgs := capturedBodies[2]["messages"].([]any)
	if _, isStr := round3Msgs[0].(map[string]any)["content"].(string); !isStr {
		t.Fatalf("expected plain string content after stripping history images, got %T", round3Msgs[0].(map[string]any)["content"])
	}

	// 删除会话必须同步清理落盘图片文件
	savedFile := filepath.Join(paths.ChatImagesDir, msgs[0].Attachments[0].FileName)
	if _, err := os.Stat(savedFile); err != nil {
		t.Fatalf("expected saved image to exist before delete: %v", err)
	}
	if err := svc.DeleteSession(sess.ID); err != nil {
		t.Fatalf("DeleteSession failed: %v", err)
	}
	if _, err := os.Stat(savedFile); !os.IsNotExist(err) {
		t.Fatalf("expected saved image to be deleted with session, err=%v", err)
	}
}

func TestServerStartRejectsAudioModel(t *testing.T) {
	tmp := t.TempDir()
	paths := config.PathsForHome(tmp)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatal(err)
	}
	defer database.Close()

	for _, tc := range []struct {
		id  string
		cfg string
	}{
		{"asr-1", `{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}`},
		{"tts-1", `{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}`},
	} {
		dir := filepath.Join(tmp, tc.id)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tc.cfg), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := database.SQL().Exec(
			`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
			 VALUES (?, ?, ?, ?, 0, 100, 'hf_cache', 1)`,
			tc.id, "Qwen/"+tc.id, dir, tc.id,
		); err != nil {
			t.Fatal(err)
		}
	}

	svc := NewService(config.NewStore(paths), database, nil, nil)
	started := false
	svc.startBackendFn = func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(stream, line string)) (*backendHandle, error) {
		started = true
		return nil, errors.New("should not start")
	}

	freePort, err := findFreeLocalPort()
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"asr-1", "tts-1"} {
		err := svc.Start(context.Background(), ServerConfig{ModelID: id, Host: "127.0.0.1", Port: freePort})
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) || appErr.Code != "unsupported_model_capability" {
			t.Fatalf("model %s: expected unsupported_model_capability, got %T: %v", id, err, err)
		}
	}
	if started {
		t.Fatal("startBackendFn must not be called for audio models")
	}
}
