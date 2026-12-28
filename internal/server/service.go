package server

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"mlx-workbench/internal/adapter"
	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/model"
	"mlx-workbench/internal/task"
	"mlx-workbench/python"
)

const (
	// StateStopped 表示 API 服务已停止。
	StateStopped = "stopped"
	// StateStarting 表示 API 服务正在启动并等待 /v1/models 就绪。
	StateStarting = "starting"
	// StateRunning 表示 API 服务已就绪并对外提供代理。
	StateRunning = "running"
	// StateFailed 表示 API 服务启动失败或异常退出。
	StateFailed = "failed"

	defaultReadyTimeout  = 120 * time.Second
	stopWaitTimeout      = 12 * time.Second
	proxyShutdownTimeout = 3 * time.Second
	maxCapturedErrLines  = 80
	sseScannerInitBuf    = 64 * 1024
	sseScannerMaxBuf     = 1 << 20
	defaultKBTopK        = 4
)

// ServerConfig 描述启动托管模型服务（mlx_lm.server、torch_server_helper.py 或 llama-server）与本地鉴权代理的配置参数。
type ServerConfig struct {
	ModelID          string  `json:"model_id"`
	GGUFPath         string  `json:"gguf_path"`
	GPULayers        int     `json:"gpu_layers"`
	AdapterID        string  `json:"adapter_id"`
	Checkpoint       string  `json:"checkpoint"`
	Host             string  `json:"host"`
	Port             int     `json:"port"`
	APIKey           string  `json:"api_key"`
	DefaultTemp      float64 `json:"default_temp"`
	DefaultTopP      float64 `json:"default_top_p"`
	DefaultMaxTokens int     `json:"default_max_tokens"`
}

// Status 描述本地 API 服务的实时状态快照。
type Status struct {
	Running      bool   `json:"running"`
	State        string `json:"state"`
	Host         string `json:"host"`
	Port         int    `json:"port"`
	ModelLabel   string `json:"model_label"`
	PID          int    `json:"pid"`
	StartedAt    int64  `json:"started_at"`
	HasAPIKey    bool   `json:"has_api_key"`
	IsVLM        bool   `json:"is_vlm"`
	ErrorMessage string `json:"error_message"`
}

// CodeSnippets 返回可直接复制调用的 curl 与 Python OpenAI SDK 示例。
type CodeSnippets struct {
	BaseURL string `json:"base_url"`
	Model   string `json:"model"`
	Curl    string `json:"curl"`
	Python  string `json:"python"`
}

// KBRetrieverFunc 是注入聊天服务的知识库检索回调函数签名。
type KBRetrieverFunc func(ctx context.Context, kbID, query string, topK int) ([]Citation, error)

// ChatRequest 描述一次流式聊天请求。
type ChatRequest struct {
	SessionID       string   `json:"session_id"`
	Prompt          string   `json:"prompt"`
	SystemPrompt    string   `json:"system_prompt"`
	SystemPromptSet bool     `json:"system_prompt_set,omitempty"`
	Temperature     *float64 `json:"temperature"`
	TopP            float64  `json:"top_p"`
	MaxTokens       int      `json:"max_tokens"`
	KBID            string   `json:"kb_id,omitempty"`
	KBTopK          int      `json:"kb_top_k,omitempty"`
	ImagePaths      []string `json:"image_paths,omitempty"`
}

// ChatDelta 描述流式输出过程中向前端推送的增量与当前累计文本。
type ChatDelta struct {
	SessionID      string `json:"session_id"`
	ReasoningDelta string `json:"reasoning_delta"`
	ContentDelta   string `json:"content_delta"`
	Reasoning      string `json:"reasoning"`
	Content        string `json:"content"`
}

type backendHandle struct {
	baseURL      string
	defaultModel string
	pid          int
	done         <-chan error
	cancel       func()
	tail         *lineTail
}

func (b *backendHandle) errorSummary(exitErr error) errorsx.AppError {
	if b != nil && b.tail != nil {
		if raw := b.tail.String(); strings.TrimSpace(raw) != "" {
			return errorsx.Translate(raw)
		}
	}
	if exitErr != nil {
		return errorsx.Translate(exitErr.Error())
	}
	return errorsx.Translate("")
}

type lineTail struct {
	mu    sync.Mutex
	lines []string
	max   int
}

func newLineTail(max int) *lineTail {
	return &lineTail{max: max}
}

func (t *lineTail) Append(line string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.lines = append(t.lines, line)
	if len(t.lines) > t.max {
		t.lines = t.lines[len(t.lines)-t.max:]
	}
}

func (t *lineTail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.Join(t.lines, "\n")
}

// Service 管理托管 mlx_lm.server 子进程、本地鉴权反向代理、流式聊天调用与聊天历史存储。
type Service struct {
	settings   *config.Store
	db         *db.DB
	tasks      *task.Manager
	envSvc     *env.Service
	scriptsDir    string
	chatImagesDir string
	proxyBaseURL  string // 仅供单元测试注入 mock HTTP 后端

	// 可注入钩子，用于单元测试隔离真实子进程与环境探测。
	startBackendFn  func(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(stream, line string)) (*backendHandle, error)
	pollReadyFn     func(ctx context.Context, baseURL string) error
	runProcessFn    func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error
	backendFn       func() string
	detectEnvFn     func(ctx context.Context) (env.Status, error)
	runtimePythonFn func() string
	readyTimeout    time.Duration

	mu         sync.RWMutex
	status     Status
	activeCfg  ServerConfig
	taskID     string
	httpServer *http.Server
	listener   net.Listener
	proxyDone  chan struct{}
	backend    *backendHandle
	cleanupFn  func()
	stopCancel context.CancelFunc
	runDone    chan struct{}
	stopping    bool
	onStatus    func(Status)
	kbRetriever KBRetrieverFunc

	chatMu     sync.Mutex
	chatCancel context.CancelFunc
	chatSeq    uint64
	activeChat uint64
	httpClient *http.Client
}

// NewService 创建 API 服务托管与流式聊天服务实例。
func NewService(settings *config.Store, database *db.DB, tasks *task.Manager, envSvc *env.Service) *Service {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DisableCompression = true

	return &Service{
		settings:     settings,
		db:           database,
		tasks:        tasks,
		envSvc:       envSvc,
		runProcessFn: task.RunProcess,
		readyTimeout: defaultReadyTimeout,
		status: Status{
			State: StateStopped,
		},
		httpClient: &http.Client{
			Transport: transport,
		},
	}
}

// SetOnStatus 注册服务状态变更回调，供上层桥接到 Wails server:status 事件。
func (s *Service) SetOnStatus(fn func(Status)) {
	s.mu.Lock()
	s.onStatus = fn
	s.mu.Unlock()
}

// SetKBRetriever 注册可选的知识库检索回调，供内置聊天挂载 RAG 使用。
func (s *Service) SetKBRetriever(fn KBRetrieverFunc) {
	s.mu.Lock()
	s.kbRetriever = fn
	s.mu.Unlock()
}

// SetScriptsDir 配置内嵌 Python 脚本目录（用于定位 torch_server_helper.py）。
func (s *Service) SetScriptsDir(dir string) {
	s.mu.Lock()
	s.scriptsDir = strings.TrimSpace(dir)
	s.mu.Unlock()
}

// GetStatus 返回当前 API 服务状态副本。
func (s *Service) GetStatus() Status {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.status
}

// Start 先绑定用户对外监听端口以消除 TOCTOU 竞争，再获取 KindServe 重任务锁、
// 启动内部 mlx_lm.server（随机空闲端口）并轮询 /v1/models 就绪后开启鉴权代理转发。
func (s *Service) Start(ctx context.Context, cfg ServerConfig) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	normalized, err := normalizeServerConfig(cfg)
	if err != nil {
		return err
	}

	s.mu.RLock()
	curState := s.status.State
	s.mu.RUnlock()
	if curState == StateRunning || curState == StateStarting {
		return errors.New("API 服务已在运行或正在启动，请先停止后再启动。")
	}

	// 在获取重任务锁与拉起子进程前直接占用目标端口，冲突时立刻返回中文 port_in_use 错误且无竞态窗口。
	ln, err := net.Listen("tcp", net.JoinHostPort(normalized.Host, strconv.Itoa(normalized.Port)))
	if err != nil {
		return errorsx.Translate(err.Error())
	}
	ownListener := true
	defer func() {
		if ownListener {
			_ = ln.Close()
		}
	}()

	var (
		modelPath  string
		modelLabel string
		isVLM      bool
	)
	if normalized.GGUFPath != "" {
		modelPath = normalized.GGUFPath
		modelLabel = filepath.Base(normalized.GGUFPath)
	} else {
		modelPath, modelLabel, err = s.lookupModel(normalized.ModelID)
		if err != nil {
			return err
		}
		capInfo := model.InspectModelCapability(modelPath)
		if capInfo.Capability == model.CapabilityASR || capInfo.Capability == model.CapabilityTTS {
			return errorsx.New(
				"unsupported_model_capability",
				"所选模型为语音模型（ASR/TTS），请在「语音工具」页面使用，不能作为聊天 API 服务启动。",
				fmt.Sprintf("model_id=%s capability=%s path=%s", normalized.ModelID, capInfo.Capability, modelPath),
			)
		}
		isVLM = capInfo.Capability == model.CapabilityVLM
	}

	stagedAdapterDir := ""
	cleanupFn := func() {}
	if normalized.AdapterID != "" {
		adapterPath, bestCkpt, err := s.lookupAdapter(normalized.AdapterID)
		if err != nil {
			return err
		}
		ckpt := normalized.Checkpoint
		if ckpt == "" {
			ckpt = bestCkpt
		}
		stagedAdapterDir, cleanupFn, err = adapter.StageCheckpointDir(adapterPath, ckpt)
		if err != nil {
			return err
		}
	}
	ownCleanup := true
	defer func() {
		if ownCleanup {
			cleanupFn()
		}
	}()

	runCtx, runCancel := context.WithCancel(context.Background())
	runDone := make(chan struct{})

	taskID := ""
	cancelForTask := func() {
		s.requestStop()
	}
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindServe, "API 服务: "+modelLabel, cancelForTask)
		if err != nil {
			runCancel()
			return err
		}
	}
	ownTask := true
	defer func() {
		if ownTask && s.tasks != nil && taskID != "" {
			s.tasks.ReleaseHeavy(taskID)
		}
	}()

	s.mu.Lock()
	if s.status.State == StateRunning || s.status.State == StateStarting {
		s.mu.Unlock()
		runCancel()
		return errors.New("API 服务已在运行或正在启动，请先停止后再启动。")
	}
	startingStatus := Status{
		Running:    false,
		State:      StateStarting,
		Host:       normalized.Host,
		Port:       normalized.Port,
		ModelLabel: modelLabel,
		HasAPIKey:  normalized.APIKey != "",
		IsVLM:      isVLM,
	}
	s.status = startingStatus
	s.activeCfg = normalized
	s.taskID = taskID
	s.listener = ln
	s.cleanupFn = cleanupFn
	s.stopCancel = runCancel
	s.runDone = runDone
	s.stopping = false
	emitFn := s.onStatus
	s.mu.Unlock()

	// 进入 StateStarting 后由本函数及后续 watchBackend 统一接管资源回收。
	ownListener = false
	ownCleanup = false
	ownTask = false

	if emitFn != nil {
		emitFn(startingStatus)
	}

	onLog := func(stream, line string) {
		if s.tasks != nil && taskID != "" {
			s.tasks.AppendLog(taskID, stream, line)
		}
	}

	backend, err := s.startBackend(runCtx, normalized, modelPath, stagedAdapterDir, taskID, onLog)
	if err != nil {
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) {
			appErr = errorsx.Translate(err.Error())
		}
		s.finalizeFailure(taskID, nil, true, nil, ln, nil, cleanupFn, runDone, appErr.Error())
		return appErr
	}

	timeout := s.readyTimeout
	if timeout <= 0 {
		timeout = defaultReadyTimeout
	}
	pollCtx, pollCancel := context.WithTimeout(runCtx, timeout)
	stopForward := context.AfterFunc(ctx, pollCancel)

	pollErrCh := make(chan error, 1)
	go func() {
		pollErrCh <- s.pollReady(pollCtx, backend.baseURL)
	}()

	select {
	case exitErr := <-backend.done:
		stopForward()
		pollCancel()
		if s.isStopping() || errors.Is(ctx.Err(), context.Canceled) {
			s.finalizeFailure(taskID, backend, true, nil, ln, nil, cleanupFn, runDone, "")
			return context.Canceled
		}
		appErr := backend.errorSummary(exitErr)
		s.finalizeFailure(taskID, backend, true, nil, ln, nil, cleanupFn, runDone, appErr.Error())
		return appErr
	case pollErr := <-pollErrCh:
		stopForward()
		pollCancel()
		if pollErr != nil {
			if s.isStopping() || errors.Is(ctx.Err(), context.Canceled) {
				s.finalizeFailure(taskID, backend, false, nil, ln, nil, cleanupFn, runDone, "")
				return context.Canceled
			}
			errMsg := "等待本地模型服务就绪超时或失败: " + pollErr.Error()
			s.finalizeFailure(taskID, backend, false, nil, ln, nil, cleanupFn, runDone, errMsg)
			return errors.New(errMsg)
		}
	}

	srv := &http.Server{
		Handler: NewAuthProxyWithDefaultModel(backend.baseURL, normalized.APIKey, backend.defaultModel),
	}
	proxyDone := make(chan struct{})
	go func() {
		defer close(proxyDone)
		_ = srv.Serve(ln)
	}()

	s.mu.Lock()
	if s.stopping {
		s.mu.Unlock()
		s.finalizeFailure(taskID, backend, false, srv, ln, proxyDone, cleanupFn, runDone, "")
		return context.Canceled
	}
	runningStatus := Status{
		Running:    true,
		State:      StateRunning,
		Host:       normalized.Host,
		Port:       normalized.Port,
		ModelLabel: modelLabel,
		PID:        backend.pid,
		StartedAt:  time.Now().UnixMilli(),
		HasAPIKey:  normalized.APIKey != "",
		IsVLM:      isVLM,
	}
	s.status = runningStatus
	s.httpServer = srv
	s.proxyDone = proxyDone
	s.backend = backend
	emitFn = s.onStatus
	s.mu.Unlock()

	if emitFn != nil {
		emitFn(runningStatus)
	}

	go s.watchBackend(taskID, backend, srv, ln, proxyDone, cleanupFn, runDone)
	return nil
}

// Stop 幂等停止当前 API 服务与关联流式对话，并等待代理端口关闭、临时目录清理与重任务锁释放完成。
func (s *Service) Stop() error {
	s.StopChat()

	s.mu.Lock()
	if s.status.State != StateRunning && s.status.State != StateStarting {
		s.mu.Unlock()
		return nil
	}
	s.stopping = true
	cancel := s.stopCancel
	srv := s.httpServer
	runDone := s.runDone
	s.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if srv != nil {
		shutdownCtx, cancelShutdown := context.WithTimeout(context.Background(), proxyShutdownTimeout)
		_ = srv.Shutdown(shutdownCtx)
		cancelShutdown()
	}
	if runDone == nil {
		return nil
	}

	timer := time.NewTimer(stopWaitTimeout)
	defer timer.Stop()
	select {
	case <-runDone:
		return nil
	case <-timer.C:
		return fmt.Errorf("停止 API 服务超时（%s）：后台进程尚未完全退出。", stopWaitTimeout)
	}
}

// Snippets 生成不包含真实 API Key 明文的 curl 与 Python OpenAI SDK 调用示例。
func (s *Service) Snippets() CodeSnippets {
	s.mu.RLock()
	st := s.status
	cfg := s.activeCfg
	s.mu.RUnlock()

	port := st.Port
	if port <= 0 {
		port = cfg.Port
	}
	if port <= 0 && s.settings != nil {
		if loaded, err := s.settings.Load(); err == nil && loaded.DefaultPort > 0 {
			port = loaded.DefaultPort
		}
	}
	if port <= 0 {
		port = config.DefaultAPIPort
	}

	host := st.Host
	if host == "" {
		host = cfg.Host
	}
	clientHost := dialableHost(host)
	baseURL := fmt.Sprintf("http://%s:%d/v1", clientHost, port)

	model := st.ModelLabel
	if model == "" {
		model = "default"
	}

	authHeader := ""
	pyAPIKey := "not-needed"
	if st.HasAPIKey {
		authHeader = " \\\n  -H \"Authorization: Bearer <YOUR_API_KEY>\""
		pyAPIKey = "<YOUR_API_KEY>"
	}

	curl := fmt.Sprintf(
		"curl %s/chat/completions \\\n  -H \"Content-Type: application/json\"%s \\\n  -d '{\n    \"model\": %q,\n    \"messages\": [{\"role\": \"user\", \"content\": \"你好\"}],\n    \"stream\": true\n  }'",
		baseURL, authHeader, model,
	)

	python := fmt.Sprintf(
		"from openai import OpenAI\n\nclient = OpenAI(\n    base_url=%q,\n    api_key=%q,\n)\n\nstream = client.chat.completions.create(\n    model=%q,\n    messages=[{\"role\": \"user\", \"content\": \"你好\"}],\n    stream=True,\n)\n\nfor chunk in stream:\n    delta = chunk.choices[0].delta.content or \"\"\n    print(delta, end=\"\", flush=True)\n",
		baseURL, pyAPIKey, model,
	)

	return CodeSnippets{
		BaseURL: baseURL,
		Model:   model,
		Curl:    curl,
		Python:  python,
	}
}

// SendChatStream 消费当前托管 API 服务的 OpenAI SSE 流，实时拆分 <think> 推理链并回调增量，
// 同时记录 ttft_ms 与 tok_per_sec 并将用户消息与最终助手消息持久化到 chat_messages。
func (s *Service) SendChatStream(ctx context.Context, req ChatRequest, onDelta func(ChatDelta)) (ChatMessage, error) {
	sessionID := strings.TrimSpace(req.SessionID)
	prompt := strings.TrimSpace(req.Prompt)
	if sessionID == "" {
		return ChatMessage{}, errors.New("会话 ID 不能为空")
	}
	if prompt == "" && len(req.ImagePaths) == 0 {
		return ChatMessage{}, errors.New("消息内容不能为空")
	}

	s.mu.RLock()
	st := s.status
	cfg := s.activeCfg
	taskID := s.taskID
	retriever := s.kbRetriever
	proxyOverride := s.proxyBaseURL
	s.mu.RUnlock()
	if !st.Running || st.State != StateRunning {
		return ChatMessage{}, errors.New("API 服务未运行，请先启动本地 API 服务后再对话。")
	}

	if len(req.ImagePaths) > MaxImagesPerMessage {
		return ChatMessage{}, errorsx.New("invalid_image", "单条消息最多只能附带 4 张图片。", fmt.Sprintf("count=%d", len(req.ImagePaths)))
	}
	if len(req.ImagePaths) > 0 && !st.IsVLM {
		return ChatMessage{}, errorsx.New("vlm_required", "当前运行的是纯文本模型，不支持识图。请先在上方切换并启动识图模型（VLM）后再发送图片。", st.ModelLabel)
	}

	var validatedImgs []ValidatedImage
	for _, imgPath := range req.ImagePaths {
		vi, verr := ValidateAndReadImage(imgPath)
		if verr != nil {
			return ChatMessage{}, verr
		}
		validatedImgs = append(validatedImgs, vi)
	}

	sess, err := s.getSession(sessionID)
	if err != nil {
		return ChatMessage{}, err
	}
	history, err := s.ListMessages(sessionID)
	if err != nil {
		return ChatMessage{}, err
	}

	systemPrompt := strings.TrimSpace(req.SystemPrompt)
	if req.SystemPromptSet {
		if systemPrompt != sess.SystemPrompt {
			if err := s.updateSessionSystemPrompt(sessionID, systemPrompt); err != nil {
				return ChatMessage{}, err
			}
			sess.SystemPrompt = systemPrompt
		}
	} else if systemPrompt == "" {
		systemPrompt = sess.SystemPrompt
	}

	chatCtx, cancel := context.WithCancel(ctx)
	s.chatMu.Lock()
	if s.chatCancel != nil {
		s.chatCancel()
	}
	s.chatSeq++
	mySeq := s.chatSeq
	s.activeChat = mySeq
	s.chatCancel = cancel
	s.chatMu.Unlock()
	defer func() {
		cancel()
		s.chatMu.Lock()
		if s.activeChat == mySeq {
			s.chatCancel = nil
		}
		s.chatMu.Unlock()
	}()

	var citations []Citation
	if kbID := strings.TrimSpace(req.KBID); kbID != "" && retriever != nil {
		topK := req.KBTopK
		if topK <= 0 {
			topK = defaultKBTopK
		}
		retrieved, retrieveErr := retriever(chatCtx, kbID, prompt, topK)
		if retrieveErr != nil {
			if errors.Is(retrieveErr, context.Canceled) || errors.Is(retrieveErr, context.DeadlineExceeded) {
				return ChatMessage{}, retrieveErr
			}
			if chatCtx.Err() != nil {
				return ChatMessage{}, chatCtx.Err()
			}
			if s.tasks != nil && taskID != "" {
				s.tasks.AppendLog(taskID, "stderr", fmt.Sprintf("[知识库警告] 检索失败，已降级为无引用对话: %v", retrieveErr))
			}
		} else if chatCtx.Err() != nil {
			return ChatMessage{}, chatCtx.Err()
		} else if len(retrieved) > 0 {
			citations = append([]Citation(nil), retrieved...)
		}
	}

	effectiveSystemPrompt := buildEffectiveSystemPrompt(systemPrompt, citations)

	type openAIMessage struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	}
	// VLM 模式下仅回放最近 1 轮含图历史消息（最多 2 张图）；纯文本模式下静默剥离全部历史图片。
	replayHistIdx := -1
	if st.IsVLM {
		for i := len(history) - 1; i >= 0; i-- {
			if history[i].Role == "user" && len(history[i].Attachments) > 0 {
				replayHistIdx = i
				break
			}
		}
	}

	messages := make([]openAIMessage, 0, len(history)+2)
	if effectiveSystemPrompt != "" {
		messages = append(messages, openAIMessage{Role: "system", Content: effectiveSystemPrompt})
	}
	for i, m := range history {
		if m.Role != "user" && m.Role != "assistant" && m.Role != "system" {
			continue
		}
		if i == replayHistIdx && st.IsVLM && len(m.Attachments) > 0 {
			limit := len(m.Attachments)
			if limit > MaxHistoryReplayImages {
				limit = MaxHistoryReplayImages
			}
			var urls []string
			for _, att := range m.Attachments[:limit] {
				if dataURL, rerr := s.ReadChatImageDataURL(att.FileName); rerr == nil {
					urls = append(urls, dataURL)
				}
			}
			messages = append(messages, openAIMessage{Role: m.Role, Content: buildMultimodalContent(m.Content, urls)})
			continue
		}
		messages = append(messages, openAIMessage{Role: m.Role, Content: m.Content})
	}

	var curDataURLs []string
	for _, vi := range validatedImgs {
		curDataURLs = append(curDataURLs, "data:"+vi.MimeType+";base64,"+base64.StdEncoding.EncodeToString(vi.Data))
	}
	messages = append(messages, openAIMessage{Role: "user", Content: buildMultimodalContent(prompt, curDataURLs)})

	var (
		temp    float64
		hasTemp bool
	)
	if req.Temperature != nil {
		temp = *req.Temperature
		if temp < 0 {
			temp = 0
		}
		hasTemp = true
	} else if cfg.DefaultTemp > 0 {
		temp = cfg.DefaultTemp
		hasTemp = true
	}
	topP := req.TopP
	if topP <= 0 {
		topP = cfg.DefaultTopP
	}
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = cfg.DefaultMaxTokens
	}

	bodyMap := map[string]any{
		"model":          st.ModelLabel,
		"messages":       messages,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if hasTemp {
		bodyMap["temperature"] = temp
	}
	if topP > 0 {
		bodyMap["top_p"] = topP
	}
	if maxTokens > 0 {
		bodyMap["max_tokens"] = maxTokens
	}

	payloadBytes, err := json.Marshal(bodyMap)
	if err != nil {
		return ChatMessage{}, fmt.Errorf("序列化聊天请求失败: %w", err)
	}

	var savedAttachments []ChatAttachment
	if len(validatedImgs) > 0 {
		savedAttachments, err = s.persistChatImages(validatedImgs)
		if err != nil {
			return ChatMessage{}, err
		}
	}

	if _, err := s.appendMessage(ChatMessage{
		SessionID:   sessionID,
		Role:        "user",
		Content:     prompt,
		ModelLabel:  st.ModelLabel,
		Attachments: savedAttachments,
	}); err != nil {
		if len(savedAttachments) > 0 {
			var names []string
			for _, a := range savedAttachments {
				names = append(names, a.FileName)
			}
			s.removeChatImageFiles(names)
		}
		return ChatMessage{}, err
	}

	endpoint := fmt.Sprintf("http://%s:%d/v1/chat/completions", dialableHost(st.Host), st.Port)
	if proxyOverride != "" {
		endpoint = strings.TrimRight(proxyOverride, "/") + "/v1/chat/completions"
	}
	httpReq, err := http.NewRequestWithContext(chatCtx, http.MethodPost, endpoint, bytes.NewReader(payloadBytes))
	if err != nil {
		return ChatMessage{}, fmt.Errorf("构造聊天请求失败: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if cfg.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}

	reqStart := time.Now()
	resp, err := s.httpClient.Do(httpReq)
	if err != nil {
		if chatCtx.Err() != nil {
			return ChatMessage{}, chatCtx.Err()
		}
		return ChatMessage{}, fmt.Errorf("请求本地 API 服务失败: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return ChatMessage{}, fmt.Errorf("本地 API 服务返回错误状态 %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	var (
		rawContent       strings.Builder
		nativeReasoning  strings.Builder
		prevReasoning    string
		prevContent      string
		ttftMs           int64
		gotFirstToken    bool
		chunkCount       int
		completionTokens int
	)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, sseScannerInitBuf), sseScannerMaxBuf)

	type sseChunk struct {
		Choices []struct {
			Delta struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"delta"`
		} `json:"choices"`
		Usage *struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, ":") {
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}

		var chunk sseChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if chunk.Usage != nil && chunk.Usage.CompletionTokens > 0 {
			completionTokens = chunk.Usage.CompletionTokens
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		deltaContent := chunk.Choices[0].Delta.Content
		deltaReasoning := chunk.Choices[0].Delta.ReasoningContent
		if deltaContent == "" && deltaReasoning == "" {
			continue
		}

		if !gotFirstToken {
			gotFirstToken = true
			ttftMs = time.Since(reqStart).Milliseconds()
		}
		chunkCount++
		if deltaReasoning != "" {
			nativeReasoning.WriteString(deltaReasoning)
		}
		if deltaContent != "" {
			rawContent.WriteString(deltaContent)
		}

		tagReasoning, cleanContent := SplitThinking(rawContent.String())
		combinedReasoning := joinNonEmpty(strings.TrimSpace(nativeReasoning.String()), tagReasoning, "\n\n")

		rDelta := incrementalDelta(prevReasoning, combinedReasoning)
		cDelta := incrementalDelta(prevContent, cleanContent)
		if onDelta != nil && (rDelta != "" || cDelta != "" || combinedReasoning != prevReasoning || cleanContent != prevContent) {
			onDelta(ChatDelta{
				SessionID:      sessionID,
				ReasoningDelta: rDelta,
				ContentDelta:   cDelta,
				Reasoning:      combinedReasoning,
				Content:        cleanContent,
			})
		}
		prevReasoning = combinedReasoning
		prevContent = cleanContent
	}

	scanErr := scanner.Err()
	tagReasoning, finalContent := SplitThinking(rawContent.String())
	finalReasoning := joinNonEmpty(strings.TrimSpace(nativeReasoning.String()), tagReasoning, "\n\n")

	tokPerSec := calcTokPerSec(completionTokens, chunkCount, finalReasoning+finalContent, time.Since(reqStart))

	if chatCtx.Err() != nil {
		if finalContent != "" || finalReasoning != "" {
			partialMsg, saveErr := s.appendMessage(ChatMessage{
				SessionID:  sessionID,
				Role:       "assistant",
				Content:    finalContent,
				Reasoning:  finalReasoning,
				TTFTMs:     ttftMs,
				TokPerSec:  tokPerSec,
				ModelLabel: st.ModelLabel,
				Citations:  citations,
			})
			if saveErr == nil {
				return partialMsg, chatCtx.Err()
			}
		}
		return ChatMessage{}, chatCtx.Err()
	}
	if scanErr != nil {
		return ChatMessage{}, fmt.Errorf("读取流式响应失败: %w", scanErr)
	}

	return s.appendMessage(ChatMessage{
		SessionID:  sessionID,
		Role:       "assistant",
		Content:    finalContent,
		Reasoning:  finalReasoning,
		TTFTMs:     ttftMs,
		TokPerSec:  tokPerSec,
		ModelLabel: st.ModelLabel,
		Citations:  citations,
	})
}

// StopChat 立即取消当前正在进行的流式对话请求。
func (s *Service) StopChat() {
	s.chatMu.Lock()
	cancel := s.chatCancel
	s.chatMu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (s *Service) startBackend(ctx context.Context, cfg ServerConfig, modelPath, adapterPath, taskID string, onLog func(stream, line string)) (*backendHandle, error) {
	if s.startBackendFn != nil {
		return s.startBackendFn(ctx, cfg, modelPath, adapterPath, taskID, onLog)
	}

	internalPort, err := findFreeLocalPort()
	if err != nil {
		return nil, fmt.Errorf("分配内部空闲端口失败: %w", err)
	}

	var (
		spec         task.ProcessSpec
		defaultModel string
	)
	isVLM := cfg.GGUFPath == "" && DetectVLMModel(modelPath)
	switch {
	case cfg.GGUFPath != "":
		spec, err = s.buildLlamaServerSpec(ctx, cfg, modelPath, internalPort)
	case s.runtimeBackend() == "torch":
		spec, err = s.buildTorchServerSpec(ctx, modelPath, adapterPath, internalPort, isVLM)
	case isVLM:
		spec, err = s.buildVLMServerSpec(modelPath, adapterPath, internalPort)
	default:
		spec, err = s.buildMLXServerSpec(modelPath, adapterPath, internalPort)
		// mlx_lm.server 将 --model 本地目录登记在 _model_map["default_model"]；统一改写为该别名以防误把 repo_id 当在线仓库拉取。
		defaultModel = "default_model"
	}
	if err != nil {
		return nil, err
	}

	tail := newLineTail(maxCapturedErrLines)
	wrappedOnLine := func(stream, line string) {
		tail.Append(line)
		if onLog != nil {
			onLog(stream, line)
		}
	}

	runFn := s.runProcessFn
	if runFn == nil {
		runFn = task.RunProcess
	}

	bCtx, bCancel := context.WithCancel(ctx)
	done := make(chan error, 1)
	go func() {
		done <- runFn(bCtx, spec, wrappedOnLine)
	}()

	return &backendHandle{
		baseURL:      fmt.Sprintf("http://127.0.0.1:%d", internalPort),
		defaultModel: defaultModel,
		done:         done,
		cancel:       bCancel,
		tail:         tail,
	}, nil
}

func (s *Service) buildLlamaServerSpec(ctx context.Context, cfg ServerConfig, ggufPath string, internalPort int) (task.ProcessSpec, error) {
	st, err := s.detectEnv(ctx)
	if err != nil {
		return task.ProcessSpec{}, fmt.Errorf("探测 llama-server 环境失败: %w", err)
	}
	llamaServerPath := strings.TrimSpace(st.LlamaServerPath)
	if llamaServerPath == "" {
		return task.ProcessSpec{}, errorsx.New(
			errorsx.CodeMissingLlamaCPP,
			"未检测到 llama-server（llama.cpp 推理服务）：请在「环境设置」中配置或安装 llama.cpp（Windows 下需包含 llama-server.exe）后再加载 GGUF 模型。",
			"llama_server_path is empty for gguf: "+ggufPath,
		)
	}
	// Go int 零值 0 在 llama-server 中代表纯 CPU；未指定或非正数时默认 -1（自动卸载全部层到 GPU）。
	ngl := cfg.GPULayers
	if ngl <= 0 {
		ngl = -1
	}
	return task.ProcessSpec{
		Cmd: llamaServerPath,
		Args: []string{
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(internalPort),
			"-m", ggufPath,
			"-ngl", strconv.Itoa(ngl),
		},
	}, nil
}

func (s *Service) buildTorchServerSpec(ctx context.Context, modelPath, adapterPath string, internalPort int, isVLM bool) (task.ProcessSpec, error) {
	st, err := s.detectEnv(ctx)
	if err != nil {
		return task.ProcessSpec{}, fmt.Errorf("探测 PyTorch 运行环境失败: %w", err)
	}
	if isVLM && !st.TorchPillowReady {
		return task.ProcessSpec{}, errorsx.New(
			errorsx.CodeMissingDependency,
			"当前 Windows PyTorch 环境缺少识图依赖 pillow，请点击「补装识图依赖 pillow」后再启动识图模型。",
			"torch_pillow_ready=false",
		)
	}
	pyPath, err := s.requireTorchPython()
	if err != nil {
		return task.ProcessSpec{}, err
	}
	scriptPath, err := s.ensureTorchServerHelperScript()
	if err != nil {
		return task.ProcessSpec{}, err
	}
	envVars, err := s.hfEnvOptional()
	if err != nil {
		return task.ProcessSpec{}, fmt.Errorf("读取运行环境变量失败: %w", err)
	}

	provider := strings.ToLower(strings.TrimSpace(st.Provider))
	if provider == "" {
		provider = "cpu"
	}
	args := []string{
		scriptPath,
		"--model", modelPath,
	}
	if adapterPath != "" {
		args = append(args, "--adapter-path", adapterPath)
	}
	args = append(args,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(internalPort),
		"--provider", provider,
	)
	if st.SelectedGPU != nil {
		args = append(args, "--gpu-index", strconv.Itoa(st.SelectedGPU.Index))
	}

	return task.ProcessSpec{
		Cmd:  pyPath,
		Args: args,
		Env:  withOfflineEnv(envVars),
	}, nil
}

func (s *Service) buildMLXServerSpec(modelPath, adapterPath string, internalPort int) (task.ProcessSpec, error) {
	if s.envSvc == nil {
		return task.ProcessSpec{}, errors.New("MLX 运行环境服务未初始化")
	}
	envVars, err := s.envSvc.HFEnv()
	if err != nil {
		return task.ProcessSpec{}, fmt.Errorf("读取 MLX 环境变量失败: %w", err)
	}

	args := []string{
		"-m", "mlx_lm.server",
		"--model", modelPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(internalPort),
	}
	if adapterPath != "" {
		args = append(args, "--adapter-path", adapterPath)
	}

	return task.ProcessSpec{
		Cmd:  s.envSvc.MLXPythonPath(),
		Args: args,
		Env:  withOfflineEnv(envVars),
	}, nil
}

func (s *Service) buildVLMServerSpec(modelPath, adapterPath string, internalPort int) (task.ProcessSpec, error) {
	if s.envSvc == nil {
		return task.ProcessSpec{}, errors.New("运行环境服务未初始化")
	}
	pyPath := s.envSvc.VLMPythonPath()
	if !isRegularFile(pyPath) {
		return task.ProcessSpec{}, errorsx.New(
			errorsx.CodeMissingDependency,
			"尚未安装 macOS 识图模型环境（mlx-vlm）：请先在「API 与聊天」提示栏或「环境设置」中一键安装识图环境。",
			"vlm-venv python not found: "+pyPath,
		)
	}
	scriptPath := filepath.Join(s.scriptsDir, "vlm_server_helper.py")
	if !isRegularFile(scriptPath) {
		return task.ProcessSpec{}, errorsx.New(
			errorsx.CodeMissingDependency,
			"未找到内置脚本 vlm_server_helper.py，请重启应用以同步脚本。",
			scriptPath,
		)
	}
	envVars, err := s.envSvc.HFEnv()
	if err != nil {
		return task.ProcessSpec{}, fmt.Errorf("读取 VLM 环境变量失败: %w", err)
	}
	args := []string{
		scriptPath,
		"--model", modelPath,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(internalPort),
	}
	if adapterPath != "" {
		args = append(args, "--adapter-path", adapterPath)
	}
	return task.ProcessSpec{
		Cmd:  pyPath,
		Args: args,
		Env:  withOfflineEnv(envVars),
	}, nil
}

func withOfflineEnv(base []string) []string {
	out := make([]string, 0, len(base)+1)
	for _, entry := range base {
		if strings.HasPrefix(entry, "HF_HUB_OFFLINE=") {
			continue
		}
		out = append(out, entry)
	}
	return append(out, "HF_HUB_OFFLINE=1")
}

func isRegularFile(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func (s *Service) runtimeBackend() string {
	if s.backendFn != nil {
		return strings.ToLower(strings.TrimSpace(s.backendFn()))
	}
	if s.envSvc != nil {
		return strings.ToLower(strings.TrimSpace(s.envSvc.Backend()))
	}
	return "mlx"
}

func (s *Service) detectEnv(ctx context.Context) (env.Status, error) {
	if s.detectEnvFn != nil {
		return s.detectEnvFn(ctx)
	}
	if s.envSvc != nil {
		return s.envSvc.Detect(ctx)
	}
	return env.Status{}, errors.New("运行环境服务未初始化")
}

func (s *Service) requireTorchPython() (string, error) {
	var pyPath string
	if s.runtimePythonFn != nil {
		pyPath = s.runtimePythonFn()
	} else if s.envSvc != nil {
		pyPath = s.envSvc.RuntimePythonPath()
	} else {
		return "", errors.New("PyTorch 运行环境服务未初始化")
	}
	if !env.IsExecutableFileForOS(runtime.GOOS, pyPath) {
		return "", errorsx.New(
			"torch_env_missing",
			"PyTorch 运行环境尚未就绪：请先前往「环境设置」完成运行时虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) ensureTorchServerHelperScript() (string, error) {
	s.mu.RLock()
	dir := s.scriptsDir
	s.mu.RUnlock()
	if dir == "" {
		return "", errors.New("未配置 Python 脚本目录，无法定位 torch_server_helper.py")
	}
	scriptPath := filepath.Join(dir, "torch_server_helper.py")
	if info, err := os.Stat(scriptPath); err == nil && info.Mode().IsRegular() {
		return scriptPath, nil
	}
	if err := python.SyncScripts(dir); err != nil {
		return "", fmt.Errorf("同步 torch_server_helper.py 失败: %w", err)
	}
	return scriptPath, nil
}

func (s *Service) hfEnvOptional() ([]string, error) {
	if s.envSvc == nil {
		return nil, nil
	}
	return s.envSvc.HFEnv()
}

func (s *Service) pollReady(ctx context.Context, baseURL string) error {
	if s.pollReadyFn != nil {
		return s.pollReadyFn(ctx, baseURL)
	}
	return defaultPollReady(ctx, baseURL)
}

func (s *Service) watchBackend(
	taskID string,
	backend *backendHandle,
	srv *http.Server,
	ln net.Listener,
	proxyDone chan struct{},
	cleanupFn func(),
	runDone chan struct{},
) {
	exitErr := <-backend.done

	s.mu.Lock()
	wasStopping := s.stopping
	s.clearHandlesLocked()
	s.mu.Unlock()

	shutdownProxy(srv, ln, proxyDone)
	if cleanupFn != nil {
		cleanupFn()
	}

	var next Status
	if wasStopping {
		next = Status{State: StateStopped}
	} else {
		next = Status{
			State:        StateFailed,
			ErrorMessage: backend.errorSummary(exitErr).Error(),
		}
	}

	s.mu.Lock()
	s.status = next
	if s.runDone == runDone {
		s.runDone = nil
	}
	emitFn := s.onStatus
	s.mu.Unlock()

	if s.tasks != nil && taskID != "" {
		s.tasks.ReleaseHeavy(taskID)
	}
	close(runDone)

	if emitFn != nil {
		emitFn(next)
	}
}

func (s *Service) finalizeFailure(
	taskID string,
	backend *backendHandle,
	backendExited bool,
	srv *http.Server,
	ln net.Listener,
	proxyDone chan struct{},
	cleanupFn func(),
	runDone chan struct{},
	errMsg string,
) {
	if backend != nil && !backendExited {
		if backend.cancel != nil {
			backend.cancel()
		}
		if backend.done != nil {
			timer := time.NewTimer(stopWaitTimeout)
			select {
			case <-backend.done:
			case <-timer.C:
			}
			timer.Stop()
		}
	}

	shutdownProxy(srv, ln, proxyDone)
	if cleanupFn != nil {
		cleanupFn()
	}

	s.mu.Lock()
	wasStopping := s.stopping
	s.clearHandlesLocked()
	var next Status
	if wasStopping || errMsg == "" {
		next = Status{State: StateStopped}
	} else {
		next = Status{
			State:        StateFailed,
			ErrorMessage: errMsg,
		}
	}
	s.status = next
	if s.runDone == runDone {
		s.runDone = nil
	}
	emitFn := s.onStatus
	s.mu.Unlock()

	if s.tasks != nil && taskID != "" {
		s.tasks.ReleaseHeavy(taskID)
	}
	close(runDone)

	if emitFn != nil {
		emitFn(next)
	}
}

func (s *Service) clearHandlesLocked() {
	s.httpServer = nil
	s.listener = nil
	s.proxyDone = nil
	s.backend = nil
	s.cleanupFn = nil
	s.stopCancel = nil
	s.taskID = ""
	s.stopping = false
}

func (s *Service) requestStop() {
	s.mu.Lock()
	s.stopping = true
	cancel := s.stopCancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (s *Service) isStopping() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stopping
}

func (s *Service) lookupModel(modelID string) (localPath, label string, err error) {
	if s.db == nil {
		return "", "", errors.New("数据库未初始化")
	}
	id := strings.TrimSpace(modelID)
	if id == "" {
		return "", "", errors.New("请选择要加载的模型")
	}
	var repoID string
	err = s.db.SQL().QueryRow(
		`SELECT local_path, COALESCE(repo_id, '') FROM models WHERE id = ?`,
		id,
	).Scan(&localPath, &repoID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", "", fmt.Errorf("未找到模型记录: %s", id)
		}
		return "", "", fmt.Errorf("查询模型记录失败: %w", err)
	}
	label = strings.TrimSpace(repoID)
	if label == "" {
		label = filepath.Base(localPath)
	}
	return localPath, label, nil
}

func (s *Service) lookupAdapter(adapterID string) (adapterPath, bestCheckpoint string, err error) {
	if s.db == nil {
		return "", "", errors.New("数据库未初始化")
	}
	id := strings.TrimSpace(adapterID)
	err = s.db.SQL().QueryRow(
		`SELECT adapter_path, COALESCE(best_checkpoint, '') FROM adapters WHERE id = ?`,
		id,
	).Scan(&adapterPath, &bestCheckpoint)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", "", fmt.Errorf("未找到 Adapter 记录: %s", id)
		}
		return "", "", fmt.Errorf("查询 Adapter 记录失败: %w", err)
	}
	return adapterPath, bestCheckpoint, nil
}

func normalizeServerConfig(cfg ServerConfig) (ServerConfig, error) {
	cfg.ModelID = strings.TrimSpace(cfg.ModelID)
	cfg.GGUFPath = strings.TrimSpace(cfg.GGUFPath)
	cfg.AdapterID = strings.TrimSpace(cfg.AdapterID)
	cfg.Checkpoint = strings.TrimSpace(cfg.Checkpoint)
	cfg.APIKey = strings.TrimSpace(cfg.APIKey)

	if cfg.GGUFPath != "" && cfg.AdapterID != "" {
		return ServerConfig{}, errorsx.New(
			"gguf_adapter_unsupported",
			"GGUF 格式暂不支持直接挂载 PEFT LoRA，请先融合后再导出 GGUF",
			"gguf_path="+cfg.GGUFPath+" adapter_id="+cfg.AdapterID,
		)
	}
	if cfg.GGUFPath != "" && cfg.ModelID != "" {
		return ServerConfig{}, errorsx.New(
			"invalid_config",
			"模型目录（model_id）与 GGUF 文件路径（gguf_path）不能同时指定。",
			"model_id="+cfg.ModelID+" gguf_path="+cfg.GGUFPath,
		)
	}

	cfg.Host = strings.TrimSpace(cfg.Host)
	if cfg.Host == "" {
		cfg.Host = "127.0.0.1"
	}
	if cfg.Host != "127.0.0.1" && cfg.Host != "0.0.0.0" {
		return ServerConfig{}, errorsx.New("invalid_host", "监听地址仅支持 127.0.0.1 或 0.0.0.0。", cfg.Host)
	}
	if cfg.Port < 1 || cfg.Port > 65535 {
		return ServerConfig{}, errorsx.New("invalid_port", "端口无效：本地 API 端口必须在 1 到 65535 之间。", fmt.Sprintf("port=%d", cfg.Port))
	}
	return cfg, nil
}

func dialableHost(host string) string {
	if host == "" || host == "0.0.0.0" {
		return "127.0.0.1"
	}
	return host
}

func findFreeLocalPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

func defaultPollReady(ctx context.Context, baseURL string) error {
	client := &http.Client{Timeout: 2 * time.Second}
	target := strings.TrimRight(baseURL, "/") + "/v1/models"
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()

	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
		if err != nil {
			return err
		}
		resp, err := client.Do(req)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func shutdownProxy(srv *http.Server, ln net.Listener, proxyDone chan struct{}) {
	if srv != nil {
		ctx, cancel := context.WithTimeout(context.Background(), proxyShutdownTimeout)
		_ = srv.Shutdown(ctx)
		cancel()
	}
	if ln != nil {
		_ = ln.Close()
	}
	if proxyDone != nil {
		timer := time.NewTimer(proxyShutdownTimeout)
		select {
		case <-proxyDone:
		case <-timer.C:
		}
		timer.Stop()
	}
}

func formatRAGContext(citations []Citation) string {
	if len(citations) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("以下是与用户问题相关的知识库参考资料。请优先依据这些资料准确回答，不要编造资料中不存在的事实；若资料不足以回答，请直接说明。\n")
	for i, c := range citations {
		docName := strings.TrimSpace(c.DocName)
		if docName == "" {
			docName = c.DocID
		}
		fmt.Fprintf(&b, "\n[%d] 文档：%s（片段 #%d）\n%s\n", i+1, docName, c.ChunkIndex, strings.TrimSpace(c.Content))
	}
	return strings.TrimRight(b.String(), "\n")
}

func buildEffectiveSystemPrompt(base string, citations []Citation) string {
	return joinNonEmpty(strings.TrimSpace(base), formatRAGContext(citations), "\n\n")
}

func incrementalDelta(prev, cur string) string {
	if len(cur) > len(prev) && strings.HasPrefix(cur, prev) {
		return cur[len(prev):]
	}
	return ""
}

func joinNonEmpty(a, b, sep string) string {
	switch {
	case a == "":
		return b
	case b == "":
		return a
	default:
		return a + sep + b
	}
}

func calcTokPerSec(completionTokens, chunkCount int, text string, elapsed time.Duration) float64 {
	tokens := completionTokens
	if tokens <= 0 {
		if chunkCount > 1 {
			tokens = chunkCount
		} else {
			tokens = estimateTokens(text)
		}
	}
	if tokens <= 0 {
		return 0
	}
	sec := elapsed.Seconds()
	if sec < 0.001 {
		sec = 0.001
	}
	return math.Round((float64(tokens)/sec)*100) / 100
}

func estimateTokens(text string) int {
	n := utf8.RuneCountInString(strings.TrimSpace(text))
	if n == 0 {
		return 0
	}
	est := n / 3
	if est < 1 {
		return 1
	}
	return est
}

func nullIfEmpty(v string) any {
	if strings.TrimSpace(v) == "" {
		return nil
	}
	return strings.TrimSpace(v)
}

func newID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
