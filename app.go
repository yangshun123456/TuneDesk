package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/wailsapp/wails/v2/pkg/runtime"

	"mlx-workbench/internal/adapter"
	"mlx-workbench/internal/config"
	"mlx-workbench/internal/dataset"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/export"
	"mlx-workbench/internal/kb"
	"mlx-workbench/internal/media"
	"mlx-workbench/internal/model"
	"mlx-workbench/internal/server"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
	"mlx-workbench/internal/train"
	"mlx-workbench/python"
)

const (
	appVersion = "0.1.0"

	// Wails 前后端事件总线名称约定。
	eventSysStats         = "sys:stats"
	eventTaskEvent        = "task:event"
	eventTaskLog          = "task:log"
	eventDownloadProgress = "download:progress"
	eventModelScanSkipped = "models:scan_skipped"
	eventTrainMetric      = "train:metric"
	eventServerStatus     = "server:status"
	eventChatDelta        = "chat:delta"
	eventChatDone         = "chat:done"
	eventChatError        = "chat:error"
	eventMediaASREvent    = "media:asr_event"

	sysmonInterval      = 2 * time.Second
	shutdownStopTimeout = 12 * time.Second
	gibBytes            = 1024.0 * 1024.0 * 1024.0
)

// TokenStatus 描述 Hugging Face Token 的配置状态与存储来源（不含明文）。
type TokenStatus struct {
	Configured bool   `json:"configured"`
	Source     string `json:"source"`
}

// CleanCopyResult 描述清洗副本导出的保留与丢弃行数。
type CleanCopyResult struct {
	Kept    int `json:"kept"`
	Dropped int `json:"dropped"`
}

// TrainMetricEvent 描述推送给前端的实时训练指标事件负载。
type TrainMetricEvent struct {
	RunID string            `json:"run_id"`
	Point train.MetricPoint `json:"point"`
}

// ChatErrorEvent 描述推送给前端的流式对话错误事件负载。
type ChatErrorEvent struct {
	SessionID   string `json:"session_id"`
	Code        string `json:"code"`
	UserMessage string `json:"user_message"`
	RawDetail   string `json:"raw_detail"`
}

// CompareStagePayload 描述对比评测阶段切换事件负载。
type CompareStagePayload struct {
	Stage string `json:"stage"`
}

// ExportRequestDTO 与 export.ExportRequest 字段完全一致，用于避免 Wails 生成保留字命名空间 `export`。
type ExportRequestDTO struct {
	BaseModelID string `json:"base_model_id"`
	AdapterID   string `json:"adapter_id"`
	Checkpoint  string `json:"checkpoint"`
	Target      string `json:"target"`
	OutputName  string `json:"output_name"`
	OutputDir   string `json:"output_dir"`
	CleanupTemp bool   `json:"cleanup_temp"`
}

// ExportPlanDTO 与 export.Plan 字段完全一致。
type ExportPlanDTO struct {
	Route           string   `json:"route"`
	NeedsDequantize bool     `json:"needs_dequantize"`
	NeedsLlamaCPP   bool     `json:"needs_llama_cpp"`
	NeedsGGUFVenv   bool     `json:"needs_gguf_venv"`
	EstTempBytes    int64    `json:"est_temp_bytes"`
	EstFinalBytes   int64    `json:"est_final_bytes"`
	PeakDiskBytes   int64    `json:"peak_disk_bytes"`
	Warnings        []string `json:"warnings"`
}

// ExportJobRecordDTO 与 export.ExportJobRecord 字段完全一致。
type ExportJobRecordDTO struct {
	ID            string `json:"id"`
	Kind          string `json:"kind"`
	SourceModelID string `json:"source_model_id"`
	AdapterID     string `json:"adapter_id"`
	Checkpoint    string `json:"checkpoint"`
	TargetFormat  string `json:"target_format"`
	OutputPath    string `json:"output_path"`
	Status        string `json:"status"`
	ErrorSummary  string `json:"error_summary"`
	CreatedAt     int64  `json:"created_at"`
}

func toExportRequest(req ExportRequestDTO) export.ExportRequest {
	return export.ExportRequest{
		BaseModelID: req.BaseModelID,
		AdapterID:   req.AdapterID,
		Checkpoint:  req.Checkpoint,
		Target:      export.TargetFormat(req.Target),
		OutputName:  req.OutputName,
		OutputDir:   req.OutputDir,
		CleanupTemp: req.CleanupTemp,
	}
}

// rpcErrorPayload 定义经 Wails RPC 错误边界序列化的结构化错误负载。
type rpcErrorPayload struct {
	Code        string           `json:"code"`
	UserMessage string           `json:"user_message"`
	RawDetail   string           `json:"raw_detail"`
	ActiveTask  *task.ActiveTask `json:"active_task,omitempty"`
}

type rpcAppError struct {
	payload rpcErrorPayload
	cause   error
}

func (e rpcAppError) Error() string {
	data, err := json.Marshal(e.payload)
	if err != nil {
		if e.payload.UserMessage != "" {
			return e.payload.UserMessage
		}
		return e.payload.RawDetail
	}
	return string(data)
}

func (e rpcAppError) Unwrap() error {
	return e.cause
}

func rpcError(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, context.Canceled) {
		return rpcAppError{
			payload: rpcErrorPayload{
				Code:        "canceled",
				UserMessage: "操作已取消。",
				RawDetail:   err.Error(),
			},
			cause: err,
		}
	}
	var appErr errorsx.AppError
	if errors.As(err, &appErr) {
		return rpcAppError{
			payload: rpcErrorPayload{
				Code:        appErr.Code,
				UserMessage: appErr.UserMessage,
				RawDetail:   appErr.RawDetail,
			},
			cause: err,
		}
	}
	var conflictErr *task.ConflictError
	if errors.As(err, &conflictErr) {
		active := conflictErr.Active
		return rpcAppError{
			payload: rpcErrorPayload{
				Code:        "task_conflict",
				UserMessage: conflictErr.Error(),
				RawDetail:   fmt.Sprintf("active_task_id=%s kind=%s", active.ID, active.Kind),
				ActiveTask:  &active,
			},
			cause: err,
		}
	}
	return err
}

// App 封装暴露给 Wails 前端的桌面应用控制面与生命周期钩子。
type App struct {
	mu           sync.Mutex
	initialized  bool
	closing      bool
	initErr      string
	ctx          context.Context
	baseCtx      context.Context
	baseCancel   context.CancelFunc
	sysStopCh    chan struct{}
	sysDoneCh    chan struct{}
	sysRunning   bool
	tokenBackend config.KeychainBackend // 仅供单元测试注入假钥匙串后端

	paths    config.Paths
	settings *config.Store
	tokens   config.TokenStore
	db       *db.DB
	tasks    *task.Manager
	env      *env.Service
	models   *model.Service
	datasets *dataset.Service
	train    *train.Service
	adapters *adapter.Service
	exports  *export.Service
	kb       *kb.Service
	media    *media.Service
	server   *server.Service

	wg sync.WaitGroup
}

// NewApp 创建 App 实例。
func NewApp() *App {
	return &App{}
}

// InitWithPaths 使用指定路径集合完成目录初始化、数据库迁移、脚本同步与全部后端服务装配。
// 可在无 Wails 窗口上下文下调用，便于集成测试隔离。
func (a *App) InitWithPaths(paths config.Paths) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.initialized {
		return nil
	}

	if err := config.EnsureDirs(paths); err != nil {
		return fmt.Errorf("初始化应用目录失败: %w", err)
	}

	settingsStore := config.NewStore(paths)
	var tokenStore config.TokenStore
	if a.tokenBackend != nil {
		tokenStore = config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), a.tokenBackend)
	} else {
		tokenStore = config.NewTokenStore(paths.AppSupportDir)
	}

	database, err := db.Open(paths.DBPath)
	if err != nil {
		return fmt.Errorf("打开数据库失败: %w", err)
	}
	if err := recoverStaleRunningRows(database); err != nil {
		_ = database.Close()
		return fmt.Errorf("恢复中断任务状态失败: %w", err)
	}

	if err := python.SyncScripts(paths.ScriptsDir); err != nil {
		_ = database.Close()
		return fmt.Errorf("同步内嵌 Python 脚本失败: %w", err)
	}

	baseCtx, baseCancel := context.WithCancel(context.Background())
	taskMgr := task.NewManager(a.handleTaskEvent)
	envSvc := env.NewService(paths, settingsStore, tokenStore, taskMgr)
	modelSvc := model.NewService(paths, settingsStore, tokenStore, database, taskMgr, envSvc)
	datasetSvc := dataset.NewService(paths, settingsStore, database, envSvc)
	trainSvc := train.NewService(paths, settingsStore, database, taskMgr, envSvc)
	adapterSvc := adapter.NewService(paths, settingsStore, database, taskMgr, envSvc, modelSvc)
	exportSvc := export.NewService(paths, settingsStore, database, taskMgr, envSvc)
	kbSvc := kb.NewService(paths, settingsStore, database, envSvc)
	mediaSvc := media.NewService(paths, envSvc, taskMgr)
	mediaSvc.SetModelLookup(func(modelID string) (media.ModelRef, error) {
		var (
			id        string
			repoID    string
			localPath string
			modelType string
		)
		err := database.SQL().QueryRow(
			`SELECT id, COALESCE(repo_id, ''), local_path, COALESCE(model_type, '') FROM models WHERE id = ?`,
			modelID,
		).Scan(&id, &repoID, &localPath, &modelType)
		if err != nil {
			return media.ModelRef{}, err
		}
		capInfo := model.InspectModelCapability(localPath)
		return media.ModelRef{
			ID:           id,
			RepoID:       repoID,
			LocalPath:    localPath,
			ModelType:    modelType,
			Format:       model.DetectModelFormat(localPath, repoID),
			Capability:   capInfo.Capability,
			TTSModelType: capInfo.TTSModelType,
		}, nil
	})
	serverSvc := server.NewService(settingsStore, database, taskMgr, envSvc)
	serverSvc.SetScriptsDir(paths.ScriptsDir)
	serverSvc.SetChatImagesDir(paths.ChatImagesDir)

	if serverSvc != nil && kbSvc != nil {
		serverSvc.SetKBRetriever(func(ctx context.Context, kbID, query string, topK int) ([]server.Citation, error) {
			res, err := kbSvc.Search(ctx, kbID, query, topK)
			if err != nil {
				return nil, err
			}
			if res.Warning != "" && taskMgr != nil {
				if active := taskMgr.Active(); active != nil && active.Kind == task.KindServe {
					taskMgr.AppendLog(active.ID, "stderr", "[知识库降级] "+res.Warning)
				}
			}
			citations := make([]server.Citation, 0, len(res.Citations))
			for _, c := range res.Citations {
				citations = append(citations, server.Citation{
					DocID:      c.DocID,
					DocName:    c.DocName,
					ChunkID:    c.ChunkID,
					ChunkIndex: c.ChunkIndex,
					Content:    c.Content,
					Score:      c.Score,
					Mode:       c.Mode,
				})
			}
			return citations, nil
		})
	}

	trainSvc.SetOnMetric(func(runID string, pt train.MetricPoint) {
		a.emit(eventTrainMetric, TrainMetricEvent{
			RunID: runID,
			Point: pt,
		})
	})
	serverSvc.SetOnStatus(func(st server.Status) {
		a.emit(eventServerStatus, st)
	})
	modelSvc.SetOnScanSkipped(func(items []model.ScanSkippedItem) {
		if items == nil {
			items = []model.ScanSkippedItem{}
		}
		a.emit(eventModelScanSkipped, items)
	})

	a.paths = paths
	a.settings = settingsStore
	a.tokens = tokenStore
	a.db = database
	a.tasks = taskMgr
	a.env = envSvc
	a.models = modelSvc
	a.datasets = datasetSvc
	a.train = trainSvc
	a.adapters = adapterSvc
	a.exports = exportSvc
	a.kb = kbSvc
	a.media = mediaSvc
	a.server = serverSvc
	a.baseCtx = baseCtx
	a.baseCancel = baseCancel
	a.closing = false
	a.initErr = ""
	a.initialized = true
	return nil
}

func recoverStaleRunningRows(database *db.DB) error {
	const interruptedMsg = "上次应用异常退出，任务已中断"
	now := time.Now().Unix()
	if _, err := database.SQL().Exec(
		`UPDATE training_runs SET status = ?, error_summary = ?, finished_at = ? WHERE status = ?`,
		train.StatusStopped, interruptedMsg, now, train.StatusRunning,
	); err != nil {
		return err
	}
	if _, err := database.SQL().Exec(
		`UPDATE export_jobs SET status = ?, error_summary = ? WHERE status = ?`,
		"stopped", interruptedMsg, "running",
	); err != nil {
		return err
	}
	return nil
}

// InitError 返回启动初始化失败的错误信息；正常初始化时返回空字符串。
func (a *App) InitError() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.initErr
}

// startup 在 Wails 启动时初始化后端服务、保存运行时上下文并启动 2 秒系统监控推送协程。
func (a *App) startup(ctx context.Context) {
	a.mu.Lock()
	a.ctx = ctx
	initialized := a.initialized
	a.mu.Unlock()

	if !initialized {
		paths, err := config.ResolvePaths()
		if err != nil {
			a.recordStartupError(ctx, fmt.Sprintf("解析应用路径失败: %v", err))
			return
		}
		if err := a.InitWithPaths(paths); err != nil {
			a.recordStartupError(ctx, fmt.Sprintf("初始化应用失败: %v", err))
			return
		}
	}

	a.startSysmonLoop()
}

func (a *App) recordStartupError(ctx context.Context, msg string) {
	a.mu.Lock()
	a.initErr = msg
	a.mu.Unlock()
	runtime.LogErrorf(ctx, "%s", msg)
	_, _ = runtime.MessageDialog(ctx, runtime.MessageDialogOptions{
		Type:    runtime.ErrorDialog,
		Title:   "TuneDesk 初始化失败",
		Message: msg,
	})
}

// beforeClose 在仍有互斥重任务运行时弹出原生确认框，避免误关窗口中断长时间训练或导出。
func (a *App) beforeClose(ctx context.Context) (prevent bool) {
	a.mu.Lock()
	tasks := a.tasks
	runtimeCtx := a.ctx
	a.mu.Unlock()

	if tasks == nil || tasks.Active() == nil || runtimeCtx == nil {
		return false
	}

	res, err := runtime.MessageDialog(ctx, runtime.MessageDialogOptions{
		Type:          runtime.QuestionDialog,
		Title:         "当前仍有任务正在运行",
		Message:       "停止当前任务并退出吗？",
		Buttons:       []string{"取消", "停止并退出"},
		DefaultButton: "取消",
		CancelButton:  "取消",
	})
	if err != nil {
		return false
	}
	return res != "停止并退出"
}

// shutdown 幂等停止系统监控协程、API 服务、活跃重任务与后台 RPC，最后关闭数据库连接。
func (a *App) shutdown(_ context.Context) {
	a.mu.Lock()
	var (
		sysStopCh  chan struct{}
		sysDoneCh  chan struct{}
		baseCancel context.CancelFunc
		mediaSvc   *media.Service
		serverSvc  *server.Service
		taskMgr    *task.Manager
	)
	a.closing = true
	if a.sysRunning {
		sysStopCh = a.sysStopCh
		sysDoneCh = a.sysDoneCh
		a.sysRunning = false
		a.sysStopCh = nil
		a.sysDoneCh = nil
	}
	baseCancel = a.baseCancel
	a.baseCancel = nil
	mediaSvc = a.media
	serverSvc = a.server
	taskMgr = a.tasks
	a.mu.Unlock()

	if sysStopCh != nil {
		close(sysStopCh)
		if sysDoneCh != nil {
			<-sysDoneCh
		}
	}

	if mediaSvc != nil {
		mediaSvc.StopAll()
	}
	if serverSvc != nil {
		_ = serverSvc.Stop()
	}
	if baseCancel != nil {
		baseCancel()
	}
	if taskMgr != nil {
		_ = taskMgr.StopActive(shutdownStopTimeout)
	}

	a.wg.Wait()

	a.mu.Lock()
	database := a.db
	a.db = nil
	a.initialized = false
	a.closing = false
	a.ctx = nil
	a.mu.Unlock()

	if database != nil {
		_ = database.Close()
	}
}

func (a *App) beginOp() (func(), error) {
	a.mu.Lock()
	if !a.initialized || a.closing || a.db == nil {
		a.mu.Unlock()
		return func() {}, errors.New("应用尚未完成初始化或正在关闭，请稍后重试。")
	}
	a.wg.Add(1)
	a.mu.Unlock()
	return a.wg.Done, nil
}

func (a *App) acquireDB() (*db.DB, func(), error) {
	a.mu.Lock()
	if !a.initialized || a.closing || a.db == nil {
		a.mu.Unlock()
		return nil, func() {}, errors.New("应用尚未完成初始化或正在关闭，请稍后重试。")
	}
	database := a.db
	a.wg.Add(1)
	a.mu.Unlock()
	return database, a.wg.Done, nil
}

func (a *App) startSysmonLoop() {
	a.mu.Lock()
	if a.sysRunning || !a.initialized {
		a.mu.Unlock()
		return
	}
	stopCh := make(chan struct{})
	doneCh := make(chan struct{})
	a.sysStopCh = stopCh
	a.sysDoneCh = doneCh
	a.sysRunning = true
	a.mu.Unlock()

	go func() {
		defer close(doneCh)
		if snap, err := a.SysSnapshot(); err == nil {
			a.emit(eventSysStats, snap)
		}
		ticker := time.NewTicker(sysmonInterval)
		defer ticker.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				if snap, err := a.SysSnapshot(); err == nil {
					a.emit(eventSysStats, snap)
				}
			}
		}
	}()
}

func (a *App) handleTaskEvent(ev task.Event) {
	if ev.Type == task.EventLog {
		a.emit(eventTaskLog, ev)
		return
	}
	a.emit(eventTaskEvent, ev)
	if ev.Kind == task.KindDownload && ev.Type == task.EventProgress {
		a.emit(eventDownloadProgress, ev)
	}
}

func (a *App) emit(eventName string, payload any) {
	a.mu.Lock()
	ctx := a.ctx
	a.mu.Unlock()
	if ctx == nil {
		return
	}
	runtime.EventsEmit(ctx, eventName, payload)
}

func (a *App) opContext() context.Context {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.baseCtx != nil {
		return a.baseCtx
	}
	return context.Background()
}

func (a *App) requireRuntimeCtx() (context.Context, error) {
	a.mu.Lock()
	ctx := a.ctx
	a.mu.Unlock()
	if ctx == nil {
		return nil, errors.New("Wails 运行时未就绪，无法打开系统对话框。")
	}
	return ctx, nil
}

func (a *App) diskProbePath() string {
	a.mu.Lock()
	settings := a.settings
	paths := a.paths
	a.mu.Unlock()

	target := paths.DefaultArtifactsDir
	if settings != nil {
		if cfg, err := settings.Load(); err == nil && strings.TrimSpace(cfg.ArtifactsRoot) != "" {
			target = cfg.ArtifactsRoot
		}
	}
	return existingAncestor(target)
}

func existingAncestor(path string) string {
	cleaned := strings.TrimSpace(path)
	if cleaned == "" {
		return "/"
	}
	cur := filepath.Clean(cleaned)
	for {
		if _, err := os.Stat(cur); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "/"
		}
		cur = parent
	}
}

// ---------- 基础与系统监控 ----------

// AppVersion 返回当前应用版本号。
func (a *App) AppVersion() string {
	return appVersion
}

// SysSnapshot 采集当前架构、芯片名、统一内存及产物卷磁盘空间快照。
func (a *App) SysSnapshot() (sysmon.Snapshot, error) {
	snap, err := sysmon.Read(a.diskProbePath())
	return snap, rpcError(err)
}

// ---------- 环境检测与安装 ----------

// EnvDetect 检测硬件架构、统一内存档位、uv 来源及双虚拟环境/工具就绪状态。
func (a *App) EnvDetect() (env.Status, error) {
	done, err := a.beginOp()
	if err != nil {
		return env.Status{}, err
	}
	defer done()
	st, err := a.env.Detect(a.opContext())
	return st, rpcError(err)
}

// EnvInstallRuntime 按当前平台创建或升级主力运行时虚拟环境（darwin -> mlx-venv，windows -> torch-venv）。
func (a *App) EnvInstallRuntime(pypiMirror string, upgrade bool) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureRuntimeVenv(a.opContext(), pypiMirror, upgrade, nil))
}

// EnvInstallMLX 保留的兼容别名，内部委托给 EnvInstallRuntime（EnsureRuntimeVenv）。
func (a *App) EnvInstallMLX(pypiMirror string, upgrade bool) error {
	return a.EnvInstallRuntime(pypiMirror, upgrade)
}

// EnvDownloadGGUFScript 下载固定标签版本的 convert_hf_to_gguf.py 脚本到 GGUF 工具目录。
func (a *App) EnvDownloadGGUFScript() (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	outPath, err := a.env.DownloadConvertHFToGGUF(a.opContext(), nil)
	return outPath, rpcError(err)
}

// EnvInstallGGUF 创建独立 GGUF 转换虚拟环境（不影响 mlx-venv）。
func (a *App) EnvInstallGGUF(pypiMirror string, convertScriptPath string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureGGUFVenv(a.opContext(), pypiMirror, convertScriptPath, nil))
}

// EnvInstallKB 创建独立知识库轻量虚拟环境（不影响 mlx-venv 与 gguf-venv）。
func (a *App) EnvInstallKB(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureKBVenv(a.opContext(), pypiMirror, nil))
}

// EnvDownloadKBModel 下载并校验知识库默认本地语义向量模型。
func (a *App) EnvDownloadKBModel() error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.DownloadKBModel(a.opContext(), nil))
}

// EnvInstallASR 创建独立语音识别虚拟环境（faster-whisper）。
func (a *App) EnvInstallASR(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureASRVenv(a.opContext(), pypiMirror, nil))
}

// EnvInstallVLM 在 macOS 创建独立识图虚拟环境（mlx-vlm）。
func (a *App) EnvInstallVLM(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureVLMVenv(a.opContext(), pypiMirror, nil))
}

// EnvInstallMLXAudio 在 macOS 创建独立 mlx-audio 虚拟环境（mlx-audio + soundfile + av）。
func (a *App) EnvInstallMLXAudio(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureMLXAudioVenv(a.opContext(), pypiMirror, nil))
}

// EnvInstallQwenAudio 创建或重装独立 qwen-audio-venv（qwen-asr + qwen-tts + av，Windows 自动适配 CUDA/CPU）。
func (a *App) EnvInstallQwenAudio(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureQwenAudioVenv(a.opContext(), pypiMirror, nil))
}

// EnvInstallTorchPillow 在 Windows torch-venv 中按需补装 pillow（带 torch_constraints.txt）。
func (a *App) EnvInstallTorchPillow(pypiMirror string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.env.EnsureTorchPillow(a.opContext(), pypiMirror, nil))
}

// ChatReadImageDataURL 安全读取聊天图片目录内指定文件并返回 base64 data URL（用于前端懒加载缩略图）。
func (a *App) ChatReadImageDataURL(fileName string) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	dataURL, err := a.server.ReadChatImageDataURL(fileName)
	return dataURL, rpcError(err)
}

// ---------- 语音工具（ASR / TTS） ----------

// ASRTranscribe 启动本地语音转文字并通过 media:asr_event 推送实时分段。
func (a *App) ASRTranscribe(req media.ASRRequest) (media.ASRResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return media.ASRResult{}, err
	}
	defer done()
	res, err := a.media.Transcribe(a.opContext(), req, func(ev media.ASREvent) {
		a.emit(eventMediaASREvent, ev)
	})
	return res, rpcError(err)
}

// ASRStop 停止当前正在执行的语音转文字任务。
func (a *App) ASRStop() {
	if a.media != nil {
		a.media.StopASR()
	}
}

// ASRStartStream 启动本地实时麦克风流式转写会话，通过 media:asr_event 推送 ready / partial / segment / done / error。
func (a *App) ASRStartStream(req media.ASRStreamRequest) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.media.StartASRStream(a.opContext(), req, func(ev media.ASREvent) {
		a.emit(eventMediaASREvent, ev)
	}))
}

// ASRPushAudioChunk 向活跃的实时流式转写会话推送一帧 16kHz 单声道 PCM16 base64 音频。
func (a *App) ASRPushAudioChunk(pcmBase64 string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.media.PushASRStreamChunk(pcmBase64))
}

// ASRStopStream 停止当前实时流式转写会话，排空尾句后返回汇总转写结果与 SRT 字幕。
func (a *App) ASRStopStream() (media.ASRResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return media.ASRResult{}, err
	}
	defer done()
	res, err := a.media.StopASRStream()
	return res, rpcError(err)
}

// TTSSynthesize 执行本地文字转语音并返回 WAV 路径与试听 Data URL。
func (a *App) TTSSynthesize(req media.TTSRequest) (media.TTSResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return media.TTSResult{}, err
	}
	defer done()
	res, err := a.media.Synthesize(a.opContext(), req)
	return res, rpcError(err)
}

// TTSStop 停止当前正在执行的语音合成任务。
func (a *App) TTSStop() {
	if a.media != nil {
		a.media.StopTTS()
	}
}

// TTSSaveAudio 将合成产物目录内的 WAV 文件安全复制到用户指定路径。
func (a *App) TTSSaveAudio(srcPath string, destPath string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.media.SaveWAVCopy(srcPath, destPath))
}

// ASRSaveText 将转写结果安全导出为 .txt 或 .srt 文件。
func (a *App) ASRSaveText(destPath string, content string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(media.SaveTranscriptFile(destPath, content))
}

// DialogPickAudioFile 打开原生文件选择框并筛选常见音频文件。
func (a *App) DialogPickAudioFile() (string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return "", err
	}
	return runtime.OpenFileDialog(ctx, runtime.OpenDialogOptions{
		Title: "选择要转写的音频文件",
		Filters: []runtime.FileFilter{
			{
				DisplayName: "音频文件 (*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.webm)",
				Pattern:     "*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.webm",
			},
		},
	})
}

// DialogPickImageFiles 打开原生多文件选择框并筛选常见图片文件。
func (a *App) DialogPickImageFiles() ([]string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return nil, err
	}
	paths, err := runtime.OpenMultipleFilesDialog(ctx, runtime.OpenDialogOptions{
		Title: "选择要上传的图片（最多 4 张）",
		Filters: []runtime.FileFilter{
			{
				DisplayName: "图片文件 (*.png;*.jpg;*.jpeg;*.webp)",
				Pattern:     "*.png;*.jpg;*.jpeg;*.webp",
			},
		},
	})
	if paths == nil {
		paths = []string{}
	}
	return paths, rpcError(err)
}

// EnvExportDiagnostics 将脱敏后的诊断信息导出为 ZIP 文件。
func (a *App) EnvExportDiagnostics(destPath string) error {
	database, release, err := a.acquireDB()
	if err != nil {
		return err
	}
	defer release()
	return rpcError(a.env.ExportDiagnosticsZip(destPath, database))
}

func (a *App) buildCacheCleanupOptions(ctx context.Context) (env.CacheCleanupOptions, error) {
	var opts env.CacheCleanupOptions
	if a.models != nil {
		dirs := a.models.HFCacheDirs()
		opts.HFCacheDirs = dirs
		scanRes := model.ScanHFCacheDirsWithDetails(dirs)
		for _, sk := range scanRes.Skipped {
			if strings.TrimSpace(sk.Path) != "" {
				opts.IncompleteHFDirs = append(opts.IncompleteHFDirs, sk.Path)
			}
		}
		if refPaths, err := a.models.ListModelPaths(ctx); err == nil {
			opts.ReferencedPaths = refPaths
		}
	} else if trimmed := strings.TrimSpace(a.paths.DefaultHFCacheDir); trimmed != "" {
		opts.HFCacheDirs = []string{trimmed}
	}
	return opts, nil
}

// EnvScanCache 只读扫描可安全清理的缓存与中断下载残留（不触碰共享 blobs/ 与有效模型）。
func (a *App) EnvScanCache() (env.CacheScanReport, error) {
	done, err := a.beginOp()
	if err != nil {
		return env.CacheScanReport{}, err
	}
	defer done()
	opts, err := a.buildCacheCleanupOptions(a.opContext())
	if err != nil {
		return env.CacheScanReport{}, rpcError(err)
	}
	report, err := a.env.ScanCache(a.opContext(), opts)
	return report, rpcError(err)
}

// EnvCleanCache 清理选中的安全缓存项；ids 为空时清理全部安全项。有活跃任务或下载时拒绝清理。
func (a *App) EnvCleanCache(ids []string) (env.CacheCleanupResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return env.CacheCleanupResult{}, err
	}
	defer done()
	if (a.tasks != nil && a.tasks.Active() != nil) || (a.models != nil && a.models.HasActiveDownloads()) {
		return env.CacheCleanupResult{}, rpcError(errorsx.New(
			"cache_cleanup_busy",
			"当前有任务或模型下载正在进行，请等待完成或先停止后再清理缓存。",
			"active task or download detected",
		))
	}
	opts, err := a.buildCacheCleanupOptions(a.opContext())
	if err != nil {
		return env.CacheCleanupResult{}, rpcError(err)
	}
	res, err := a.env.CleanCache(a.opContext(), opts, ids)
	return res, rpcError(err)
}

// ---------- 设置与 HF Token ----------

// SettingsGet 读取当前应用设置。
func (a *App) SettingsGet() (config.Settings, error) {
	done, err := a.beginOp()
	if err != nil {
		return config.Settings{}, err
	}
	defer done()
	cfg, err := a.settings.Load()
	return cfg, rpcError(err)
}

// SettingsSave 校验并原子保存应用设置。
func (a *App) SettingsSave(s config.Settings) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.settings.Save(s))
}

// SettingsGetHFTokenStatus 返回 HF Token 是否已配置及其存储来源（绝不返回明文）。
func (a *App) SettingsGetHFTokenStatus() (TokenStatus, error) {
	done, err := a.beginOp()
	if err != nil {
		return TokenStatus{}, err
	}
	defer done()
	tok, source, err := a.tokens.GetHFTokenWithSource()
	if err != nil {
		return TokenStatus{}, rpcError(err)
	}
	return TokenStatus{
		Configured: strings.TrimSpace(tok) != "",
		Source:     source,
	}, nil
}

// SettingsSetHFToken 保存 HF Token（优先写入 macOS Keychain，失败时回退 0600 文件）。
func (a *App) SettingsSetHFToken(token string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.tokens.SetHFToken(token))
}

// SettingsDeleteHFToken 清理已保存的 HF Token。
func (a *App) SettingsDeleteHFToken() error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.tokens.DeleteHFToken())
}

// ---------- 原生文件对话框与 Finder ----------

// SelectDirectory 打开原生目录选择框并返回所选路径。
func (a *App) SelectDirectory(title string) (string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return "", err
	}
	return runtime.OpenDirectoryDialog(ctx, runtime.OpenDialogOptions{
		Title: title,
	})
}

// SelectFile 打开原生文件选择框并返回所选路径。
func (a *App) SelectFile(title string, patterns []string) (string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return "", err
	}
	opts := runtime.OpenDialogOptions{
		Title:   title,
		Filters: buildFileFilters(patterns),
	}
	return runtime.OpenFileDialog(ctx, opts)
}

// DialogPickGGUFFile 打开原生文件选择框并筛选 *.gguf 模型文件。
func (a *App) DialogPickGGUFFile() (string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return "", err
	}
	return runtime.OpenFileDialog(ctx, runtime.OpenDialogOptions{
		Title: "选择 GGUF 模型文件",
		Filters: []runtime.FileFilter{
			{
				DisplayName: "GGUF 模型文件 (*.gguf)",
				Pattern:     "*.gguf",
			},
		},
	})
}

// SelectFiles 打开原生多文件选择框并返回所选路径列表。
func (a *App) SelectFiles(title string, patterns []string) ([]string, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return nil, err
	}
	opts := runtime.OpenDialogOptions{
		Title:   title,
		Filters: buildFileFilters(patterns),
	}
	paths, err := runtime.OpenMultipleFilesDialog(ctx, opts)
	if paths == nil {
		paths = []string{}
	}
	return paths, rpcError(err)
}

// SaveFile 打开原生保存文件对话框并返回目标路径。
func (a *App) SaveFile(title string, defaultFilename string, patterns []string) (string, error) {
	ctx, err := a.requireRuntimeCtx()
	if err != nil {
		return "", err
	}
	opts := runtime.SaveDialogOptions{
		Title:           title,
		DefaultFilename: defaultFilename,
		Filters:         buildFileFilters(patterns),
	}
	return runtime.SaveFileDialog(ctx, opts)
}

func buildFileFilters(patterns []string) []runtime.FileFilter {
	cleaned := make([]string, 0, len(patterns))
	for _, p := range patterns {
		if trimmed := strings.TrimSpace(p); trimmed != "" {
			cleaned = append(cleaned, trimmed)
		}
	}
	if len(cleaned) == 0 {
		return nil
	}
	return []runtime.FileFilter{
		{
			DisplayName: "支持的文件",
			Pattern:     strings.Join(cleaned, ";"),
		},
	}
}

// RevealInFinder 在 macOS Finder 中定位并高亮显示指定文件或目录。
func (a *App) RevealInFinder(path string) error {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return errors.New("路径不能为空。")
	}
	cleanPath := filepath.Clean(trimmed)
	if _, err := os.Stat(cleanPath); err != nil {
		return fmt.Errorf("目标路径不存在或不可访问: %s", cleanPath)
	}
	if err := exec.Command("open", "-R", "--", cleanPath).Run(); err != nil {
		return fmt.Errorf("在 Finder 中打开失败: %w", err)
	}
	return nil
}

// ---------- 任务状态与日志 ----------

// TaskActive 返回当前正在运行的互斥重任务快照；无活跃任务时返回 nil。
func (a *App) TaskActive() *task.ActiveTask {
	a.mu.Lock()
	mgr := a.tasks
	a.mu.Unlock()
	if mgr == nil {
		return nil
	}
	return mgr.Active()
}

// TaskStopActive 停止当前活跃的互斥重任务。
func (a *App) TaskStopActive() error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.tasks.StopActive(shutdownStopTimeout))
}

// TaskLogs 返回指定任务最近最多 2000 行日志。
func (a *App) TaskLogs(taskID string) []task.LogLine {
	a.mu.Lock()
	mgr := a.tasks
	a.mu.Unlock()
	if mgr == nil {
		return []task.LogLine{}
	}
	logs := mgr.Logs(taskID)
	if logs == nil {
		return []task.LogLine{}
	}
	return logs
}

// ---------- 模型库 ----------

// ModelPresets 返回当前平台后端对应的内置推荐模型目录。
func (a *App) ModelPresets() []model.PresetModel {
	a.mu.Lock()
	envSvc := a.env
	a.mu.Unlock()
	if envSvc == nil {
		return model.DefaultPresets()
	}
	return model.PresetsForBackend(envSvc.Backend())
}

// ModelSearchHF 通过 Hugging Face Hub 搜索模型。
func (a *App) ModelSearchHF(query string, limit int) ([]model.HFModelItem, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	items, err := a.models.SearchHF(a.opContext(), query, limit)
	if items == nil {
		items = []model.HFModelItem{}
	}
	return items, rpcError(err)
}

// ModelSearchHFPage 分页搜索 Hugging Face Hub 模型（空关键词默认浏览热门文本模型）。
func (a *App) ModelSearchHFPage(query string, page, pageSize int) (model.HFSearchPage, error) {
	done, err := a.beginOp()
	if err != nil {
		return model.HFSearchPage{}, err
	}
	defer done()
	res, err := a.models.SearchHFPage(a.opContext(), query, page, pageSize)
	if res.Items == nil {
		res.Items = []model.HFModelItem{}
	}
	return res, rpcError(err)
}

// ModelSearchHFFiltered 支持按类别（HF pipeline_tag / "all"）、参数量与估算下载体积范围分页搜索 Hugging Face Hub 模型。
func (a *App) ModelSearchHFFiltered(opts model.HFSearchOptions) (model.HFSearchPage, error) {
	done, err := a.beginOp()
	if err != nil {
		return model.HFSearchPage{}, err
	}
	defer done()
	res, err := a.models.SearchHFPageFiltered(a.opContext(), opts)
	if res.Items == nil {
		res.Items = []model.HFModelItem{}
	}
	return res, rpcError(err)
}

// ModelStartDownload 启动可并行的模型下载任务并返回任务 ID。
func (a *App) ModelStartDownload(repoID string) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	id, err := a.models.StartDownload(a.opContext(), repoID)
	return id, rpcError(err)
}

// ModelCancelDownload 取消指定 ID 的下载任务。
func (a *App) ModelCancelDownload(taskID string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.models.CancelDownload(taskID))
}

// ModelScanAndList 扫描全部 HF 缓存目录并返回合并后的本地模型列表。
func (a *App) ModelScanAndList() ([]model.ModelRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.models.ScanAndList(a.opContext())
	if list == nil {
		list = []model.ModelRecord{}
	}
	return list, rpcError(err)
}

// ModelImportLocal 校验并导入本地模型目录。
func (a *App) ModelImportLocal(dirPath, alias string) (model.ModelRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return model.ModelRecord{}, err
	}
	defer done()
	rec, err := a.models.ImportLocal(dirPath, alias)
	return rec, rpcError(err)
}

// ModelDelete 删除模型记录并可选删除本地文件，返回曾关联的 Adapter 数量。
func (a *App) ModelDelete(modelID string, deleteFiles bool) (int, error) {
	done, err := a.beginOp()
	if err != nil {
		return 0, err
	}
	defer done()
	affected, err := a.models.Delete(modelID, deleteFiles)
	return affected, rpcError(err)
}

// ModelStartConvert 启动 mlx_lm.convert 模型转换重任务。
func (a *App) ModelStartConvert(req model.ConvertRequest) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	id, err := a.models.StartConvert(a.opContext(), req)
	return id, rpcError(err)
}

// ---------- 训练数据集 ----------

// DatasetList 返回全部数据集记录。
func (a *App) DatasetList() ([]dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.datasets.List()
	if list == nil {
		list = []dataset.DatasetRecord{}
	}
	return list, rpcError(err)
}

// DatasetValidateFile 校验本地 JSONL 文件并返回结构化报告。
func (a *App) DatasetValidateFile(path string) (dataset.ValidationReport, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.ValidationReport{}, err
	}
	defer done()
	rep, err := a.datasets.ValidateFile(path)
	return rep, rpcError(err)
}

// DatasetRename 更新指定数据集的显示名称（不改变磁盘路径）。
func (a *App) DatasetRename(id, name string) (dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.DatasetRecord{}, err
	}
	defer done()
	rec, err := a.datasets.Rename(id, name)
	return rec, rpcError(err)
}

// DatasetImportSingleFile 校验并切分单个 JSONL 文件为新的不可变数据集版本。
func (a *App) DatasetImportSingleFile(name, srcPath string, trainPct, validPct, testPct int, seed int64, skipInvalid bool) (dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.DatasetRecord{}, err
	}
	defer done()
	rec, err := a.datasets.ImportSingleFile(name, srcPath, trainPct, validPct, testPct, seed, skipInvalid)
	return rec, rpcError(err)
}

// DatasetImportDirectory 校验并导入包含 train/valid(/test).jsonl 的目录。
func (a *App) DatasetImportDirectory(name, dirPath string) (dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.DatasetRecord{}, err
	}
	defer done()
	rec, err := a.datasets.ImportDirectory(name, dirPath)
	return rec, rpcError(err)
}

// DatasetExportCleanCopy 导出清洗后的 JSONL 副本并返回保留/丢弃行数。
func (a *App) DatasetExportCleanCopy(srcPath, destPath string) (CleanCopyResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return CleanCopyResult{}, err
	}
	defer done()
	kept, dropped, err := a.datasets.ExportCleanCopy(srcPath, destPath)
	return CleanCopyResult{Kept: kept, Dropped: dropped}, rpcError(err)
}

// DatasetOptimizeJSONL 按小模型训练需求清洗优化 JSONL 并另存为新文件。
func (a *App) DatasetOptimizeJSONL(srcPath, destPath string, opts dataset.OptimizeOptions) (dataset.OptimizeReport, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.OptimizeReport{}, err
	}
	defer done()
	rep, err := a.datasets.OptimizeJSONL(srcPath, destPath, opts)
	return rep, rpcError(err)
}

// DatasetAppendPendingMessage 将单组对话追加到指定 messages 数据集的回流暂存区。
func (a *App) DatasetAppendPendingMessage(datasetID string, messages []dataset.ChatTurn) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.datasets.AppendPendingMessage(datasetID, messages))
}

// DatasetMergePending 将 pending.jsonl 与原数据集融合生成新的不可变版本。
func (a *App) DatasetMergePending(datasetID, newName string, trainPct, validPct, testPct int, seed int64) (dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.DatasetRecord{}, err
	}
	defer done()
	rec, err := a.datasets.MergePendingAsNewVersion(datasetID, newName, trainPct, validPct, testPct, seed)
	return rec, rpcError(err)
}

// DatasetCreateMessages 从多组对话快速创建 messages 格式数据集。
func (a *App) DatasetCreateMessages(name string, initialMessages [][]dataset.ChatTurn) (dataset.DatasetRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.DatasetRecord{}, err
	}
	defer done()
	rec, err := a.datasets.CreateMessagesDataset(name, initialMessages)
	return rec, rpcError(err)
}

// DatasetTokenStats 使用目标模型分词器统计训练集 token 长度分布。
func (a *App) DatasetTokenStats(datasetID, modelPath string, maxSeq int) (dataset.TokenStats, error) {
	done, err := a.beginOp()
	if err != nil {
		return dataset.TokenStats{}, err
	}
	defer done()
	stats, err := a.datasets.TokenStats(a.opContext(), datasetID, modelPath, maxSeq)
	return stats, rpcError(err)
}

// DatasetPreviewChatTemplate 预览前 limit 条样本经 chat_template 渲染后的结果。
func (a *App) DatasetPreviewChatTemplate(datasetID, modelPath string, limit int) ([]dataset.TemplatePreview, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	items, err := a.datasets.PreviewChatTemplate(a.opContext(), datasetID, modelPath, limit)
	if items == nil {
		items = []dataset.TemplatePreview{}
	}
	return items, rpcError(err)
}

// DatasetDelete 删除数据集记录并可选移除目录文件。
func (a *App) DatasetDelete(id string, deleteFiles bool) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.datasets.Delete(id, deleteFiles))
}

// ---------- 微调训练 ----------

func (a *App) totalMemGB() float64 {
	snap, err := sysmon.Read(a.diskProbePath())
	if err != nil || snap.TotalMemBytes == 0 {
		return 16
	}
	return float64(snap.TotalMemBytes) / gibBytes
}

func (a *App) lookupModelMeta(modelID string) (sizeBytes int64, quantBits int, err error) {
	trimmed := strings.TrimSpace(modelID)
	if trimmed == "" {
		return 0, 0, nil
	}
	database, release, err := a.acquireDB()
	if err != nil {
		return 0, 0, err
	}
	defer release()
	var qb sql.NullInt64
	err = database.SQL().QueryRow(`SELECT size_bytes, quant_bits FROM models WHERE id = ?`, trimmed).Scan(&sizeBytes, &qb)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return 0, 0, fmt.Errorf("未找到模型记录: %s", trimmed)
		}
		return 0, 0, fmt.Errorf("查询模型元数据失败: %w", err)
	}
	if qb.Valid {
		quantBits = int(qb.Int64)
	}
	return sizeBytes, quantBits, nil
}

func (a *App) lookupDatasetTrainCount(datasetID string) (int, error) {
	trimmed := strings.TrimSpace(datasetID)
	if trimmed == "" {
		return 0, nil
	}
	database, release, err := a.acquireDB()
	if err != nil {
		return 0, err
	}
	defer release()
	var count int
	err = database.SQL().QueryRow(`SELECT train_count FROM datasets WHERE id = ?`, trimmed).Scan(&count)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return 0, fmt.Errorf("未找到数据集记录: %s", trimmed)
		}
		return 0, fmt.Errorf("查询数据集样本数失败: %w", err)
	}
	return count, nil
}

// TrainRecommendPreset 基于当前统一内存、所选模型量化/体积与数据集样本数生成推荐超参。
func (a *App) TrainRecommendPreset(preset, baseModelID, datasetID string) (train.RunConfig, error) {
	done, err := a.beginOp()
	if err != nil {
		return train.RunConfig{}, err
	}
	defer done()
	sizeBytes, quantBits, err := a.lookupModelMeta(baseModelID)
	if err != nil {
		return train.RunConfig{}, rpcError(err)
	}
	trainCount, err := a.lookupDatasetTrainCount(datasetID)
	if err != nil {
		return train.RunConfig{}, rpcError(err)
	}
	cfg := train.RecommendPreset(preset, a.totalMemGB(), quantBits, sizeBytes, trainCount)
	cfg.BaseModelID = strings.TrimSpace(baseModelID)
	cfg.DatasetID = strings.TrimSpace(datasetID)
	return cfg, nil
}

// TrainEstimateMemory 基于训练超参与模型元数据估算峰值统一内存/显存区间与风险等级。
func (a *App) TrainEstimateMemory(cfg train.RunConfig) (train.MemoryEstimate, error) {
	done, err := a.beginOp()
	if err != nil {
		return train.MemoryEstimate{}, err
	}
	defer done()
	sizeBytes, quantBits, err := a.lookupModelMeta(cfg.BaseModelID)
	if err != nil {
		return train.MemoryEstimate{}, rpcError(err)
	}
	totalMemGB := a.totalMemGB()
	backend := "mlx"
	if a.env != nil {
		backend = strings.ToLower(strings.TrimSpace(a.env.Backend()))
	}
	if backend != "torch" {
		return train.EstimateMemory(cfg, sizeBytes, quantBits, totalMemGB), nil
	}
	provider := strings.TrimSpace(cfg.Provider)
	budgetGB := totalMemGB * 0.75
	if a.env != nil {
		if st, ok := a.env.CachedStatus(); ok {
			provider, budgetGB = resolveTorchEstimateInputs(cfg.Provider, st, totalMemGB)
		} else if st, detectErr := a.env.Detect(a.opContext()); detectErr == nil {
			provider, budgetGB = resolveTorchEstimateInputs(cfg.Provider, st, totalMemGB)
		}
	}
	return train.EstimateMemoryForBackend(cfg, sizeBytes, backend, provider, budgetGB), nil
}

func resolveTorchEstimateInputs(cfgProvider string, st env.Status, fallbackTotalMemGB float64) (provider string, budgetGB float64) {
	provider = strings.TrimSpace(cfgProvider)
	if provider == "" && strings.TrimSpace(st.Provider) != "" {
		provider = strings.TrimSpace(st.Provider)
	}
	totalMemGB := fallbackTotalMemGB
	if st.TotalMemGB > 0 {
		totalMemGB = st.TotalMemGB
	}
	if !strings.EqualFold(provider, "cpu") && st.VRAMGB > 0 {
		return provider, st.VRAMGB
	}
	return provider, totalMemGB * 0.75
}

// TrainStart 启动 LoRA/DoRA/QLoRA 微调任务并返回 runID。
func (a *App) TrainStart(cfg train.RunConfig) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	id, err := a.train.Start(a.opContext(), cfg)
	return id, rpcError(err)
}

// TrainStop 停止当前正在运行的训练任务。
func (a *App) TrainStop() error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.train.Stop())
}

// TrainListRuns 返回全部训练历史记录。
func (a *App) TrainListRuns() ([]train.TrainingRunRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.train.ListRuns()
	if list == nil {
		list = []train.TrainingRunRecord{}
	}
	return list, rpcError(err)
}

// TrainGetMetrics 返回指定训练任务的全部 Loss 与性能指标点。
func (a *App) TrainGetMetrics(runID string) ([]train.MetricPoint, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.train.GetMetrics(runID)
	if list == nil {
		list = []train.MetricPoint{}
	}
	return list, rpcError(err)
}

// TrainDeleteRun 删除训练任务记录并可选删除受管运行目录。
func (a *App) TrainDeleteRun(runID string, deleteFiles bool) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.train.DeleteRun(runID, deleteFiles))
}

// ---------- LoRA Adapter 管理与融合 ----------

// AdapterList 返回全部 Adapter 记录及检查点列表。
func (a *App) AdapterList() ([]adapter.AdapterRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.adapters.List()
	if list == nil {
		list = []adapter.AdapterRecord{}
	}
	return list, rpcError(err)
}

// AdapterImportExternal 导入外部 LoRA Adapter 目录。
func (a *App) AdapterImportExternal(name, baseModelID, dirPath, notes string) (adapter.AdapterRecord, error) {
	done, err := a.beginOp()
	if err != nil {
		return adapter.AdapterRecord{}, err
	}
	defer done()
	rec, err := a.adapters.ImportExternal(name, baseModelID, dirPath, notes)
	return rec, rpcError(err)
}

// AdapterUpdateMeta 更新 Adapter 名称与备注。
func (a *App) AdapterUpdateMeta(id, name, notes string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.adapters.UpdateMeta(id, name, notes))
}

// AdapterDeleteCheckpoint 删除指定 Adapter 下的单个检查点文件。
func (a *App) AdapterDeleteCheckpoint(id, filename string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.adapters.DeleteCheckpoint(id, filename))
}

// AdapterPruneCheckpointsKeepTop 按验证损失仅保留排名前 keepTop 的检查点，并返回清理统计。
func (a *App) AdapterPruneCheckpointsKeepTop(id string, keepTop int, keepFinal bool) (adapter.PruneResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return adapter.PruneResult{}, err
	}
	defer done()
	res, err := a.adapters.PruneCheckpointsKeepTop(id, keepTop, keepFinal)
	return res, rpcError(err)
}

// AdapterDelete 删除 Adapter 记录并可选清理磁盘文件。
func (a *App) AdapterDelete(id string, deleteFiles bool) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.adapters.DeleteAdapter(id, deleteFiles))
}

// AdapterCompareBaseVsLoRA 顺序执行基座与基座+LoRA 对比评测，避免同时驻留两份模型。
func (a *App) AdapterCompareBaseVsLoRA(req adapter.CompareRequest) (adapter.CompareResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return adapter.CompareResult{}, err
	}
	defer done()
	res, err := a.adapters.CompareBaseVsLoRA(a.opContext(), req, func(stage string) {
		a.emit(eventTaskEvent, task.Event{
			Type:    "compare:stage",
			Kind:    task.KindCompareEval,
			Payload: CompareStagePayload{Stage: stage},
		})
	})
	return res, rpcError(err)
}

// AdapterStartFuse 启动 mlx_lm.fuse 权重融合任务并返回 jobID。
func (a *App) AdapterStartFuse(req adapter.FuseRequest) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	id, err := a.adapters.StartFuse(a.opContext(), req)
	return id, rpcError(err)
}

// ---------- GGUF 导出与 Ollama ----------

// ExportPreviewPlan 预览导出路由、依赖要求、峰值磁盘空间与风险提示。
func (a *App) ExportPreviewPlan(req ExportRequestDTO) (ExportPlanDTO, error) {
	done, err := a.beginOp()
	if err != nil {
		return ExportPlanDTO{}, err
	}
	defer done()
	plan, err := a.exports.PreviewPlan(toExportRequest(req))
	if err != nil {
		return ExportPlanDTO{}, rpcError(err)
	}
	warnings := plan.Warnings
	if warnings == nil {
		warnings = []string{}
	}
	return ExportPlanDTO{
		Route:           plan.Route,
		NeedsDequantize: plan.NeedsDequantize,
		NeedsLlamaCPP:   plan.NeedsLlamaCPP,
		NeedsGGUFVenv:   plan.NeedsGGUFVenv,
		EstTempBytes:    plan.EstTempBytes,
		EstFinalBytes:   plan.EstFinalBytes,
		PeakDiskBytes:   plan.PeakDiskBytes,
		Warnings:        warnings,
	}, nil
}

// ExportStart 启动 GGUF 导出任务并返回 jobID。
func (a *App) ExportStart(req ExportRequestDTO) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	id, err := a.exports.StartExport(a.opContext(), toExportRequest(req))
	return id, rpcError(err)
}

// ExportWriteModelfile 生成 Ollama Modelfile 并返回文件路径。
func (a *App) ExportWriteModelfile(ggufPath, modelType, systemPrompt string) (string, error) {
	done, err := a.beginOp()
	if err != nil {
		return "", err
	}
	defer done()
	outPath, err := a.exports.WriteModelfile(ggufPath, modelType, systemPrompt)
	return outPath, rpcError(err)
}

// ExportImportToOllama 调用 `ollama create` 将模型导入本地 Ollama。
func (a *App) ExportImportToOllama(modelName, modelfilePath string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.exports.ImportToOllama(a.opContext(), modelName, modelfilePath))
}

// ExportListJobs 返回全部 GGUF 导出历史记录。
func (a *App) ExportListJobs() ([]ExportJobRecordDTO, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.exports.ListJobs()
	if err != nil {
		return nil, rpcError(err)
	}
	out := make([]ExportJobRecordDTO, 0, len(list))
	for _, rec := range list {
		out = append(out, ExportJobRecordDTO{
			ID:            rec.ID,
			Kind:          rec.Kind,
			SourceModelID: rec.SourceModelID,
			AdapterID:     rec.AdapterID,
			Checkpoint:    rec.Checkpoint,
			TargetFormat:  rec.TargetFormat,
			OutputPath:    rec.OutputPath,
			Status:        rec.Status,
			ErrorSummary:  rec.ErrorSummary,
			CreatedAt:     rec.CreatedAt,
		})
	}
	return out, nil
}

// ---------- 知识库（RAG） ----------

// KBCreateBase 创建新的本地知识库。
func (a *App) KBCreateBase(name, description string, chunkSize, chunkOverlap int) (kb.KBBase, error) {
	done, err := a.beginOp()
	if err != nil {
		return kb.KBBase{}, err
	}
	defer done()
	base, err := a.kb.CreateBase(name, description, chunkSize, chunkOverlap)
	return base, rpcError(err)
}

// KBListBases 返回全部知识库及其统计信息。
func (a *App) KBListBases() ([]kb.KBBase, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.kb.ListBases()
	if list == nil {
		list = []kb.KBBase{}
	}
	return list, rpcError(err)
}

// KBRenameBase 更新知识库名称与描述。
func (a *App) KBRenameBase(id, name, description string) (kb.KBBase, error) {
	done, err := a.beginOp()
	if err != nil {
		return kb.KBBase{}, err
	}
	defer done()
	base, err := a.kb.RenameBase(id, name, description)
	return base, rpcError(err)
}

// KBDeleteBase 删除指定知识库及其关联文档与切片。
func (a *App) KBDeleteBase(id string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.kb.DeleteBase(id))
}

// KBImportDocuments 批量导入文档到指定知识库，向量不可用时自动降级为关键词索引（BM25）。
func (a *App) KBImportDocuments(kbID string, filePaths []string) (kb.ImportDocResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return kb.ImportDocResult{}, err
	}
	defer done()
	res, err := a.kb.ImportDocuments(a.opContext(), kbID, filePaths)
	if res.Documents == nil {
		res.Documents = []kb.KBDocument{}
	}
	if res.Warnings == nil {
		res.Warnings = []string{}
	}
	return res, rpcError(err)
}

// KBListDocuments 返回指定知识库下的全部文档。
func (a *App) KBListDocuments(kbID string) ([]kb.KBDocument, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.kb.ListDocuments(kbID)
	if list == nil {
		list = []kb.KBDocument{}
	}
	return list, rpcError(err)
}

// KBDeleteDocument 删除指定文档及其切片。
func (a *App) KBDeleteDocument(docID string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.kb.DeleteDocument(docID))
}

// KBBackfillEmbeddings 为指定知识库中缺少向量的切片补建向量索引。
func (a *App) KBBackfillEmbeddings(kbID string) (kb.BackfillResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return kb.BackfillResult{}, err
	}
	defer done()
	res, err := a.kb.BackfillEmbeddings(a.opContext(), kbID, nil)
	return res, rpcError(err)
}

// KBSearch 在指定知识库中执行 BM25 或混合检索并返回命中引用。
func (a *App) KBSearch(kbID, query string, topK int) (kb.SearchResult, error) {
	done, err := a.beginOp()
	if err != nil {
		return kb.SearchResult{}, err
	}
	defer done()
	res, err := a.kb.Search(a.opContext(), kbID, query, topK)
	if res.Citations == nil {
		res.Citations = []kb.Citation{}
	}
	return res, rpcError(err)
}

// ---------- 本地 OpenAI 兼容 API 服务 ----------

// ServerStart 启动托管 mlx_lm.server 与本地鉴权代理。
func (a *App) ServerStart(cfg server.ServerConfig) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.server.Start(a.opContext(), cfg))
}

// ServerStop 幂等停止本地 API 服务。
func (a *App) ServerStop() error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.server.Stop())
}

// ServerStatus 返回当前本地 API 服务运行状态。
func (a *App) ServerStatus() server.Status {
	a.mu.Lock()
	svc := a.server
	a.mu.Unlock()
	if svc == nil {
		return server.Status{State: server.StateStopped}
	}
	return svc.GetStatus()
}

// ServerSnippets 返回不含明文密钥的 curl 与 Python SDK 调用示例。
func (a *App) ServerSnippets() server.CodeSnippets {
	a.mu.Lock()
	svc := a.server
	a.mu.Unlock()
	if svc == nil {
		return server.CodeSnippets{}
	}
	return svc.Snippets()
}

// ---------- 内置对话工作台 ----------

// ChatListSessions 返回全部聊天会话。
func (a *App) ChatListSessions() ([]server.ChatSession, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.server.ListSessions()
	if list == nil {
		list = []server.ChatSession{}
	}
	return list, rpcError(err)
}

// ChatCreateSession 新建聊天会话。
func (a *App) ChatCreateSession(title, systemPrompt, modelLabel string) (server.ChatSession, error) {
	done, err := a.beginOp()
	if err != nil {
		return server.ChatSession{}, err
	}
	defer done()
	sess, err := a.server.CreateSession(title, systemPrompt, modelLabel)
	return sess, rpcError(err)
}

// ChatRenameSession 重命名指定会话。
func (a *App) ChatRenameSession(id, title string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.server.RenameSession(id, title))
}

// ChatDeleteSession 删除指定会话及其消息。
func (a *App) ChatDeleteSession(id string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.server.DeleteSession(id))
}

// ChatListMessages 返回指定会话的全部消息记录。
func (a *App) ChatListMessages(sessionID string) ([]server.ChatMessage, error) {
	done, err := a.beginOp()
	if err != nil {
		return nil, err
	}
	defer done()
	list, err := a.server.ListMessages(sessionID)
	if list == nil {
		list = []server.ChatMessage{}
	}
	return list, rpcError(err)
}

// ChatClearSession 清空指定会话下的全部消息。
func (a *App) ChatClearSession(sessionID string) error {
	done, err := a.beginOp()
	if err != nil {
		return err
	}
	defer done()
	return rpcError(a.server.ClearSession(sessionID))
}

// ChatSendStream 发送流式对话请求并实时推送 chat:delta，完成时推送 chat:done，异常或取消时推送 chat:error。
func (a *App) ChatSendStream(req server.ChatRequest) (server.ChatMessage, error) {
	done, err := a.beginOp()
	if err != nil {
		return server.ChatMessage{}, err
	}
	defer done()

	msg, err := a.server.SendChatStream(a.opContext(), req, func(delta server.ChatDelta) {
		a.emit(eventChatDelta, delta)
	})
	if err != nil {
		errEv := ChatErrorEvent{
			SessionID:   req.SessionID,
			Code:        errorsx.CodeUnknown,
			UserMessage: err.Error(),
			RawDetail:   err.Error(),
		}
		if errors.Is(err, context.Canceled) {
			errEv.Code = "canceled"
			errEv.UserMessage = "已停止生成。"
			a.emit(eventChatError, errEv)
			return msg, rpcAppError{
				payload: rpcErrorPayload{
					Code:        "canceled",
					UserMessage: "已停止生成。",
					RawDetail:   err.Error(),
				},
				cause: err,
			}
		}
		var appErr errorsx.AppError
		if errors.As(err, &appErr) {
			errEv.Code = appErr.Code
			errEv.UserMessage = appErr.UserMessage
			errEv.RawDetail = appErr.RawDetail
		}
		a.emit(eventChatError, errEv)
		return msg, rpcError(err)
	}

	a.emit(eventChatDone, msg)
	return msg, nil
}

// ChatStop 立即取消当前流式生成。
func (a *App) ChatStop() {
	a.mu.Lock()
	svc := a.server
	a.mu.Unlock()
	if svc != nil {
		svc.StopChat()
	}
}
