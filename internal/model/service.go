package model

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
	"mlx-workbench/python"
)

const (
	defaultSearchLimit   = 20
	maxSearchLimit       = 100
	defaultSearchTimeout = 25 * time.Second
	maxCapturedErrLines  = 80
	gibBytes             = 1024.0 * 1024.0 * 1024.0
)

// HFModelItem 描述 Hugging Face Hub 搜索返回的模型摘要。
type HFModelItem struct {
	RepoID       string   `json:"repo_id"`
	Author       string   `json:"author"`
	Downloads    int64    `json:"downloads"`
	Likes        int64    `json:"likes"`
	PipelineTag  string   `json:"pipeline_tag"`
	Tags         []string `json:"tags"`
	LastModified string   `json:"last_modified"`
	Gated        bool     `json:"gated"`
	Private      bool     `json:"private"`
	ParamsTotal  int64    `json:"params_total"`
	QuantBits    int      `json:"quant_bits"`
	EstSizeBytes int64    `json:"est_size_bytes"`
}

// HFSearchOptions 描述按关键词、类别（pipeline_tag）、参数量与估算下载体积范围分页搜索 HF 模型的参数。
type HFSearchOptions struct {
	Query     string `json:"query"`
	Category  string `json:"category"` // "" 保持旧默认；"all" 不限类别；其他为 HF pipeline_tag
	MinParams int64  `json:"min_params"`
	MaxParams int64  `json:"max_params"`
	MinBytes   int64  `json:"min_bytes"`
	MaxBytes   int64  `json:"max_bytes"`
	OnlyUsable bool   `json:"only_usable"`
	Page       int    `json:"page"`
	PageSize  int    `json:"page_size"`
}

// HFSearchPage 描述 Hugging Face Hub 模型搜索的分页返回结果。
type HFSearchPage struct {
	Items    []HFModelItem `json:"items"`
	Page     int           `json:"page"`
	PageSize int           `json:"page_size"`
	HasMore  bool          `json:"has_more"`
}

// ConvertRequest 描述调用 mlx_lm.convert 将 HF 模型转换为 MLX 格式的请求参数。
type ConvertRequest struct {
	SourcePath string `json:"source_path"`
	OutputDir  string `json:"output_dir"`
	Quantize   bool   `json:"quantize"`
	QBits      int    `json:"q_bits"`
	RepoID     string `json:"repo_id"`
}

type hfHelperEvent struct {
	Event      string        `json:"event"`
	Items      []HFModelItem `json:"items"`
	HasMore    bool          `json:"has_more"`
	TotalBytes int64         `json:"total_bytes"`
	Downloaded int64         `json:"downloaded"`
	Total      int64         `json:"total"`
	Speed      float64       `json:"speed"`
	Path       string        `json:"path"`
	Message    string        `json:"message"`
}

// Service 管理推荐模型目录、HF 搜索下载、本地扫描导入、删除以及 mlx_lm.convert 转换任务。
type Service struct {
	paths    config.Paths
	settings *config.Store
	tokens   config.TokenStore
	db       *db.DB
	tasks    *task.Manager
	envSvc   *env.Service

	dlMu      sync.Mutex
	dlCancels map[string]context.CancelFunc

	scanMu        sync.Mutex
	lastSkipped   []ScanSkippedItem
	onScanSkipped func([]ScanSkippedItem)

	// 测试注入钩子，默认使用真实系统实现。
	backendFn       func() string
	runtimePythonFn func() string
	readSysmonFn    func(diskPath string) (sysmon.Snapshot, error)
	runProcessFn    func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error
	searchTimeout   time.Duration
}

// NewService 创建模型库服务实例。
func NewService(paths config.Paths, settings *config.Store, tokens config.TokenStore, database *db.DB, tasks *task.Manager, envSvc *env.Service) *Service {
	return &Service{
		paths:        paths,
		settings:     settings,
		tokens:       tokens,
		db:           database,
		tasks:        tasks,
		envSvc:       envSvc,
		dlCancels:    make(map[string]context.CancelFunc),
		readSysmonFn: sysmon.Read,
		runProcessFn: task.RunProcess,
	}
}

// SetOnScanSkipped 注册每次扫描结束后透出跳过目录列表的回调（在锁外调用）。
func (s *Service) SetOnScanSkipped(fn func([]ScanSkippedItem)) {
	s.scanMu.Lock()
	s.onScanSkipped = fn
	s.scanMu.Unlock()
}

// LastScanSkipped 返回最近一次扫描被跳过的缓存目录副本。
func (s *Service) LastScanSkipped() []ScanSkippedItem {
	s.scanMu.Lock()
	defer s.scanMu.Unlock()
	return cloneScanSkipped(s.lastSkipped)
}

func cloneScanSkipped(src []ScanSkippedItem) []ScanSkippedItem {
	if len(src) == 0 {
		return nil
	}
	out := make([]ScanSkippedItem, len(src))
	copy(out, src)
	return out
}

// Presets 返回当前平台后端对应的内置推荐模型列表。
func (s *Service) Presets() []PresetModel {
	return PresetsForBackend(s.backend())
}

// SearchHF 调用 python/hf_helper.py 搜索 Hugging Face Hub 模型（兼容旧调用方）。
func (s *Service) SearchHF(ctx context.Context, query string, limit int) ([]HFModelItem, error) {
	page, err := s.SearchHFPage(ctx, query, 1, limit)
	if err != nil {
		return nil, err
	}
	return page.Items, nil
}

// SearchHFPage 调用 python/hf_helper.py 分页搜索 Hugging Face Hub 模型。
// 当 query 为空时，macOS (mlx) 默认浏览 mlx-community 热门文本模型，Windows (torch) 默认浏览全部热门文本模型；
// 当 query 非空时不限制 author/filter，支持全局搜索。
func (s *Service) SearchHFPage(ctx context.Context, query string, page, pageSize int) (HFSearchPage, error) {
	return s.SearchHFPageFiltered(ctx, HFSearchOptions{
		Query:    query,
		Page:     page,
		PageSize: pageSize,
	})
}

// SearchHFPageFiltered 支持按类别（HF pipeline_tag / "all"）与参数量上下限筛选并分页返回模型列表。
func (s *Service) SearchHFPageFiltered(ctx context.Context, opts HFSearchOptions) (HFSearchPage, error) {
	if err := ctx.Err(); err != nil {
		return HFSearchPage{}, err
	}
	page := opts.Page
	pageSize := opts.PageSize
	if page <= 0 {
		page = 1
	}
	if pageSize <= 0 {
		pageSize = defaultSearchLimit
	}
	if pageSize > maxSearchLimit {
		pageSize = maxSearchLimit
	}
	offset := (page - 1) * pageSize
	if offset > 500 {
		return HFSearchPage{Items: []HFModelItem{}, Page: page, PageSize: pageSize, HasMore: false}, nil
	}

	pythonPath, err := s.requireRuntimePython()
	if err != nil {
		return HFSearchPage{}, err
	}
	helperScript, err := s.ensureHFHelperScript()
	if err != nil {
		return HFSearchPage{}, err
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return HFSearchPage{}, err
	}

	trimmedQuery := strings.TrimSpace(opts.Query)
	category := strings.TrimSpace(opts.Category)
	args := []string{
		helperScript, "search",
		"--query", trimmedQuery,
		"--offset", strconv.Itoa(offset),
		"--limit", strconv.Itoa(pageSize),
	}
	switch category {
	case "":
		// 兼容旧调用方：空关键词默认浏览热门语言模型，非空全局搜索。
		if trimmedQuery == "" {
			if s.backend() != "torch" {
				args = append(args, "--author", "mlx-community", "--filter", "text-generation")
			} else {
				args = append(args, "--filter", "text-generation")
			}
		}
	case "all":
		// 全部类别：不限 author 与 filter。
	default:
		// 仅 macOS + 空关键词 + text-generation 默认浏览 mlx-community；其他类别放开作者限制以免空列表。
		if s.backend() != "torch" && trimmedQuery == "" && category == "text-generation" {
			args = append(args, "--author", "mlx-community")
		}
		args = append(args, "--filter", category)
	}
	if opts.MinParams > 0 {
		args = append(args, "--min-params", strconv.FormatInt(opts.MinParams, 10))
	}
	if opts.MaxParams > 0 {
		args = append(args, "--max-params", strconv.FormatInt(opts.MaxParams, 10))
	}
	if opts.MinBytes > 0 {
		args = append(args, "--min-bytes", strconv.FormatInt(opts.MinBytes, 10))
	}
	if opts.MaxBytes > 0 {
		args = append(args, "--max-bytes", strconv.FormatInt(opts.MaxBytes, 10))
	}
	if opts.OnlyUsable {
		args = append(args, "--only-usable", "--backend", s.backend())
	}

	spec := task.ProcessSpec{
		Cmd:  pythonPath,
		Args: args,
		Env:  hfEnv,
	}

	var (
		mu       sync.Mutex
		items    []HFModelItem
		hasMore  bool
		gotDone  bool
		jsonErr  string
		captured []string
	)
	searchTimeout := s.effectiveSearchTimeout()
	searchCtx, cancel := context.WithTimeout(ctx, searchTimeout)
	defer cancel()

	runFn := s.processRunner()
	runErr := runFn(searchCtx, spec, func(stream, line string) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return
		}
		if stream == "stdout" {
			var ev hfHelperEvent
			if json.Unmarshal([]byte(trimmed), &ev) == nil && ev.Event != "" {
				mu.Lock()
				switch ev.Event {
				case "done":
					items = ev.Items
					hasMore = ev.HasMore
					gotDone = true
				case "error":
					jsonErr = ev.Message
				}
				mu.Unlock()
				return
			}
		}
		mu.Lock()
		captured = appendTail(captured, trimmed, maxCapturedErrLines)
		mu.Unlock()
	})

	if errors.Is(runErr, context.DeadlineExceeded) && ctx.Err() == nil {
		endpoint := hfEndpointFromEnv(hfEnv)
		timeoutLabel := formatSearchTimeout(searchTimeout)
		return HFSearchPage{}, errorsx.New(
			errorsx.CodeNetworkTimeout,
			fmt.Sprintf("搜索模型超时（当前地址 %s 超过 %s 未响应）：请检查网络或代理连接，或在「环境设置」中切换 Hugging Face 源后重试。", endpoint, timeoutLabel),
			fmt.Sprintf("hf_helper search timed out after %s (endpoint=%s): %v", searchTimeout, endpoint, runErr),
		)
	}
	if errors.Is(runErr, context.Canceled) || errors.Is(runErr, context.DeadlineExceeded) {
		return HFSearchPage{}, runErr
	}
	if jsonErr != "" {
		return HFSearchPage{}, s.translateErr(jsonErr)
	}
	if runErr != nil {
		raw := strings.Join(captured, "\n")
		if raw != "" {
			raw = raw + "\n" + runErr.Error()
		} else {
			raw = runErr.Error()
		}
		return HFSearchPage{}, s.translateErr(raw)
	}
	if !gotDone {
		return HFSearchPage{}, s.translateErr("hf_helper search 未返回结果：" + strings.Join(captured, "\n"))
	}
	if items == nil {
		items = []HFModelItem{}
	}
	return HFSearchPage{
		Items:    items,
		Page:     page,
		PageSize: pageSize,
		HasMore:  hasMore,
	}, nil
}

// StartDownload 启动可并发的模型下载轻任务（不占重任务互斥锁）。
// 启动前尝试查询模型体积并预检磁盘剩余空间；完成后自动调用 ScanAndList 入库。
func (s *Service) StartDownload(ctx context.Context, repoID string) (string, error) {
	trimmedRepo := strings.TrimSpace(repoID)
	if trimmedRepo == "" {
		return "", errors.New("模型仓库 ID 不能为空")
	}

	pythonPath, err := s.requireRuntimePython()
	if err != nil {
		return "", err
	}
	helperScript, err := s.ensureHFHelperScript()
	if err != nil {
		return "", err
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return "", err
	}
	cacheDir, err := s.primaryHFCacheDir()
	if err != nil {
		return "", err
	}

	runFn := s.processRunner()
	sysmonFn := s.sysmonReader()

	// 预检模型大小与目标磁盘剩余空间。
	infoBytes, infoErr := s.queryModelSize(ctx, pythonPath, helperScript, hfEnv, trimmedRepo, runFn)
	if infoErr != nil {
		if errors.Is(infoErr, context.Canceled) || errors.Is(infoErr, context.DeadlineExceeded) {
			return "", infoErr
		}
		var appErr errorsx.AppError
		if errors.As(infoErr, &appErr) && appErr.Code == errorsx.CodeHFAuthGated {
			return "", appErr
		}
	}
	if infoBytes > 0 {
		neededBytes := estimateRemainingDownloadBytes(cacheDir, trimmedRepo, infoBytes)
		if neededBytes > 0 {
			diskTarget := existingAncestor(cacheDir)
			snap, statErr := sysmonFn(diskTarget)
			if statErr == nil && snap.FreeDiskBytes < uint64(neededBytes) {
				needGB := float64(neededBytes) / gibBytes
				freeGB := float64(snap.FreeDiskBytes) / gibBytes
				msg := fmt.Sprintf("磁盘空间不足：下载「%s」预计还需 %.2f GB，当前磁盘可用空间仅 %.2f GB，请清理磁盘或更换缓存目录后重试。", trimmedRepo, needGB, freeGB)
				return "", errorsx.New("insufficient_disk", msg, fmt.Sprintf("need=%d total=%d free=%d path=%s", neededBytes, infoBytes, snap.FreeDiskBytes, diskTarget))
			}
		}
	}

	dlCtx, cancel := context.WithCancel(ctx)
	var taskID string
	if s.tasks != nil {
		taskID = s.tasks.StartLight(task.KindDownload, "下载模型 "+trimmedRepo)
	} else {
		taskID = "download-" + newID()
	}

	s.dlMu.Lock()
	s.dlCancels[taskID] = cancel
	s.dlMu.Unlock()

	go func() {
		defer func() {
			s.dlMu.Lock()
			delete(s.dlCancels, taskID)
			s.dlMu.Unlock()
			cancel()
			if s.tasks != nil {
				s.tasks.FinishLight(taskID)
			}
		}()

		if mkErr := os.MkdirAll(cacheDir, 0o755); mkErr != nil {
			s.logLine(taskID, "stderr", fmt.Sprintf("创建缓存目录失败: %v", mkErr))
			s.updateProgress(taskID, 0, "下载失败：无法创建缓存目录")
			return
		}

		spec := task.ProcessSpec{
			Cmd:  pythonPath,
			Args: []string{helperScript, "download", "--repo-id", trimmedRepo, "--cache-dir", cacheDir},
			Env:  hfEnv,
		}

		var (
			mu             sync.Mutex
			jsonErr        string
			downloadedPath string
			captured       []string
		)
		runErr := runFn(dlCtx, spec, func(stream, line string) {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" {
				return
			}
			if stream == "stdout" {
				var ev hfHelperEvent
				if json.Unmarshal([]byte(trimmed), &ev) == nil && ev.Event != "" {
					switch ev.Event {
					case "progress":
						pct := 0.0
						if ev.Total > 0 {
							pct = float64(ev.Downloaded) / float64(ev.Total)
							if pct < 0 {
								pct = 0
							}
							if pct > 0.99 {
								pct = 0.99
							}
						}
						msg := formatDownloadProgress(ev.Downloaded, ev.Total, ev.Speed)
						s.updateProgress(taskID, pct, msg)
					case "done":
						if ev.Path != "" {
							mu.Lock()
							downloadedPath = ev.Path
							mu.Unlock()
							s.logLine(taskID, "stdout", "模型文件已下载至: "+ev.Path)
						}
						s.updateProgress(taskID, 0.99, "下载传输完成，正在校验/落盘并扫描模型库…")
					case "error":
						mu.Lock()
						jsonErr = ev.Message
						mu.Unlock()
					}
					return
				}
			}
			mu.Lock()
			captured = appendTail(captured, trimmed, maxCapturedErrLines)
			mu.Unlock()
			s.logLine(taskID, stream, trimmed)
		})

		if errors.Is(runErr, context.Canceled) || dlCtx.Err() != nil {
			s.logLine(taskID, "stderr", "下载已取消。")
			s.updateProgress(taskID, 0, "下载已取消")
			return
		}
		if jsonErr != "" {
			appErr := s.translateErr(jsonErr)
			s.logLine(taskID, "stderr", appErr.UserMessage)
			s.updateProgress(taskID, 0, "下载失败："+appErr.UserMessage)
			return
		}
		if runErr != nil {
			raw := strings.Join(captured, "\n")
			if raw != "" {
				raw = raw + "\n" + runErr.Error()
			} else {
				raw = runErr.Error()
			}
			appErr := s.translateErr(raw)
			s.logLine(taskID, "stderr", appErr.UserMessage)
			s.updateProgress(taskID, 0, "下载失败："+appErr.UserMessage)
			return
		}

		models, skipped, scanErr := s.scanAndListWithDetails(context.Background())
		if scanErr != nil {
			s.logLine(taskID, "stderr", fmt.Sprintf("下载完成，但自动扫描模型库失败: %v", scanErr))
			s.updateProgress(taskID, 1.0, "下载完成，但自动扫描模型库失败，请查看日志")
			return
		}

		mu.Lock()
		dlPath := downloadedPath
		mu.Unlock()
		if isDownloadedModelRegistered(models, trimmedRepo, dlPath) {
			s.updateProgress(taskID, 1.0, "下载完成并已加入模型库")
			s.logLine(taskID, "stdout", fmt.Sprintf("模型「%s」下载完成并已登记到模型库。", trimmedRepo))
			return
		}

		skipReason := findSkipReasonForRepo(skipped, trimmedRepo)
		if len(skipped) > 0 {
			for _, sk := range skipped {
				s.logLine(taskID, "stderr", fmt.Sprintf("扫描跳过「%s」（%s）：%s", sk.RepoID, sk.Path, sk.Reason))
			}
		}
		if skipReason == "" {
			skipReason = "未在缓存目录扫描到有效模型（可能缺少 config.json 或 *.safetensors）"
			if dlPath != "" {
				s.logLine(taskID, "stderr", fmt.Sprintf("模型「%s」下载路径为 %s，但未被扫描器识别。", trimmedRepo, dlPath))
			}
		}
		s.logLine(taskID, "stderr", fmt.Sprintf("模型「%s」下载已完成，但未加入本地模型库：%s", trimmedRepo, skipReason))
		s.updateProgress(taskID, 1.0, fmt.Sprintf("下载已完成，但未加入本地模型库：%s", skipReason))
	}()

	return taskID, nil
}

// CancelDownload 取消指定 ID 的运行中下载任务。
func (s *Service) CancelDownload(taskID string) error {
	s.dlMu.Lock()
	cancel, ok := s.dlCancels[taskID]
	if ok {
		delete(s.dlCancels, taskID)
	}
	s.dlMu.Unlock()
	if !ok {
		return fmt.Errorf("未找到运行中的下载任务: %s", taskID)
	}
	cancel()
	return nil
}

// ScanAndList 扫描 settings.HFCacheDirs 多根目录并合并 SQLite 中手动导入/转换/融合模型记录。
// 重复扫描按规范路径去重，不会产生重复记录。
// HasActiveDownloads 返回当前是否有正在进行的模型下载任务。
func (s *Service) HasActiveDownloads() bool {
	s.dlMu.Lock()
	defer s.dlMu.Unlock()
	return len(s.dlCancels) > 0
}

// HFCacheDirs 返回当前应用扫描使用的全部 Hugging Face 缓存根目录列表。
func (s *Service) HFCacheDirs() []string {
	return s.hfCacheDirs()
}

// ListModelPaths 返回 SQLite models 表中登记的全部本地模型路径（用于保护缓存清理不误删已引用目录）。
func (s *Service) ListModelPaths(ctx context.Context) ([]string, error) {
	rows, err := s.listDBModels(ctx)
	if err != nil {
		return nil, err
	}
	paths := make([]string, 0, len(rows))
	for _, r := range rows {
		if trimmed := strings.TrimSpace(r.LocalPath); trimmed != "" {
			paths = append(paths, trimmed)
		}
	}
	return paths, nil
}

func (s *Service) ScanAndList(ctx context.Context) ([]ModelRecord, error) {
	models, _, err := s.scanAndListWithDetails(ctx)
	return models, err
}

func (s *Service) scanAndListWithDetails(ctx context.Context) ([]ModelRecord, []ScanSkippedItem, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	dirs := s.hfCacheDirs()
	scanRes := ScanHFCacheDirsWithDetails(dirs)
	scanned := scanRes.Models

	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}

	existing, err := s.listDBModels(ctx)
	if err != nil {
		return nil, nil, err
	}
	byCanon := make(map[string]ModelRecord, len(existing))
	for _, rec := range existing {
		byCanon[canonicalPath(rec.LocalPath)] = rec
	}

	scannedCanons := make(map[string]struct{}, len(scanned))
	now := time.Now().Unix()
	for _, rec := range scanned {
		canon := canonicalPath(rec.LocalPath)
		scannedCanons[canon] = struct{}{}
		if prev, exists := byCanon[canon]; exists {
			repoID := rec.RepoID
			if repoID == "" {
				repoID = prev.RepoID
			}
			source := prev.Source
			if source == "" {
				source = SourceHFCache
			}
			if _, err := s.db.SQL().ExecContext(
				ctx,
				`UPDATE models SET repo_id = ?, model_type = ?, quant_bits = ?, size_bytes = ?, source = ? WHERE id = ?`,
				repoID, rec.ModelType, rec.QuantBits, rec.SizeBytes, source, prev.ID,
			); err != nil {
				return nil, nil, fmt.Errorf("更新模型记录失败: %w", err)
			}
			continue
		}

		id := newID()
		if _, err := s.db.SQL().ExecContext(
			ctx,
			`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?)
			 ON CONFLICT(local_path) DO UPDATE SET
			   repo_id = excluded.repo_id,
			   model_type = excluded.model_type,
			   quant_bits = excluded.quant_bits,
			   size_bytes = excluded.size_bytes`,
			id, rec.RepoID, rec.LocalPath, rec.ModelType, rec.QuantBits, rec.SizeBytes, SourceHFCache, now,
		); err != nil {
			return nil, nil, fmt.Errorf("登记扫描模型失败: %w", err)
		}
		byCanon[canon] = ModelRecord{ID: id, LocalPath: rec.LocalPath, Source: SourceHFCache}
	}

	allRows, err := s.listDBModels(ctx)
	if err != nil {
		return nil, nil, err
	}
	// 不从 SQLite 删除缺失的 hf_cache 行，避免外接盘暂时拔出触发 ON DELETE SET NULL 清空 adapters.base_model_id；
	// 仅在返回列表中过滤本次扫描未命中的 hf_cache 记录，保留 manual/converted/fused 记录。
	result := make([]ModelRecord, 0, len(allRows))
	for _, row := range allRows {
		if row.Source == SourceHFCache {
			if _, ok := scannedCanons[canonicalPath(row.LocalPath)]; !ok {
				continue
			}
		}
		result = append(result, row)
	}

	skippedCopy := cloneScanSkipped(scanRes.Skipped)
	s.scanMu.Lock()
	s.lastSkipped = cloneScanSkipped(skippedCopy)
	cb := s.onScanSkipped
	s.scanMu.Unlock()
	if cb != nil {
		cb(cloneScanSkipped(skippedCopy))
	}
	return result, skippedCopy, nil
}

func isDownloadedModelRegistered(models []ModelRecord, repoID, downloadedPath string) bool {
	canonDL := ""
	if strings.TrimSpace(downloadedPath) != "" {
		canonDL = canonicalPath(downloadedPath)
	}
	for _, m := range models {
		if canonDL != "" && canonicalPath(m.LocalPath) == canonDL {
			return true
		}
		if strings.EqualFold(strings.TrimSpace(m.RepoID), strings.TrimSpace(repoID)) {
			return true
		}
	}
	return false
}

func findSkipReasonForRepo(skipped []ScanSkippedItem, repoID string) string {
	trimmed := strings.TrimSpace(repoID)
	expectedFolder := "models--" + strings.ReplaceAll(trimmed, "/", "--")
	for _, sk := range skipped {
		if strings.EqualFold(strings.TrimSpace(sk.RepoID), trimmed) {
			return sk.Reason
		}
		if strings.EqualFold(filepath.Base(sk.Path), expectedFolder) {
			return sk.Reason
		}
	}
	return ""
}

// ImportLocal 校验本地模型目录（config.json + tokenizer + *.safetensors）并写入 SQLite 模型库。
func (s *Service) ImportLocal(dirPath string, alias string) (ModelRecord, error) {
	trimmed := strings.TrimSpace(dirPath)
	if trimmed == "" {
		return ModelRecord{}, errors.New("模型目录路径不能为空")
	}
	absDir, err := filepath.Abs(trimmed)
	if err != nil {
		return ModelRecord{}, fmt.Errorf("解析模型目录路径失败: %w", err)
	}
	absDir = filepath.Clean(absDir)

	insp, err := inspectModelDir(absDir, true)
	if err != nil {
		return ModelRecord{}, fmt.Errorf("本地模型目录校验失败: %w", err)
	}

	repoID := strings.TrimSpace(alias)
	if repoID == "" {
		repoID = filepath.Base(absDir)
	}

	return s.upsertModelRecord(repoID, absDir, insp, SourceManual)
}

// Delete 删除模型记录，可选同时删除本地模型文件，并返回曾关联到该模型的 adapter 数量。
func (s *Service) Delete(modelID string, deleteFiles bool) (int, error) {
	id := strings.TrimSpace(modelID)
	if id == "" {
		return 0, errors.New("模型 ID 不能为空")
	}

	var localPath, source string
	err := s.db.SQL().QueryRow(
		`SELECT local_path, source FROM models WHERE id = ?`,
		id,
	).Scan(&localPath, &source)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return 0, fmt.Errorf("未找到模型记录: %s", id)
		}
		return 0, fmt.Errorf("查询模型记录失败: %w", err)
	}

	var target string
	if deleteFiles && strings.TrimSpace(localPath) != "" {
		target = filepath.Clean(removeTargetForModel(localPath, source))
		if s.isProtectedPath(target) {
			return 0, errorsx.New("invalid_path", "拒绝删除系统或应用关键目录。", target)
		}
	}

	var affectedAdapters int
	if err := s.db.SQL().QueryRow(
		`SELECT COUNT(*) FROM adapters WHERE base_model_id = ?`,
		id,
	).Scan(&affectedAdapters); err != nil {
		return 0, fmt.Errorf("统计关联 Adapter 失败: %w", err)
	}

	if _, err := s.db.SQL().Exec(`DELETE FROM models WHERE id = ?`, id); err != nil {
		return affectedAdapters, fmt.Errorf("删除模型记录失败: %w", err)
	}

	if target != "" {
		if err := os.RemoveAll(target); err != nil {
			return affectedAdapters, fmt.Errorf("删除模型文件失败: %w", err)
		}
	}

	return affectedAdapters, nil
}

// StartConvert 获取重任务锁并调用 mlx_lm.convert 将 HF 模型转换（及可选量化）为 MLX 格式。
func (s *Service) StartConvert(ctx context.Context, req ConvertRequest) (string, error) {
	if s.backend() == "torch" {
		return "", errorsx.New(
			"convert_mlx_unsupported",
			"HF 转 MLX 格式仅支持在 macOS（Apple Silicon）上执行；Windows 平台请直接下载或导入标准 Hugging Face（safetensors）模型。",
			"backend=torch",
		)
	}
	srcRaw := strings.TrimSpace(req.SourcePath)
	dstRaw := strings.TrimSpace(req.OutputDir)
	if srcRaw == "" {
		return "", errors.New("源模型路径不能为空")
	}
	if dstRaw == "" {
		return "", errors.New("输出目录不能为空")
	}

	absSrc, err := filepath.Abs(srcRaw)
	if err != nil {
		return "", fmt.Errorf("解析源模型路径失败: %w", err)
	}
	absSrc = filepath.Clean(absSrc)
	if fi, err := os.Stat(absSrc); err != nil || !fi.IsDir() {
		return "", errors.New("源模型目录不存在或不可访问")
	}

	absDst, err := filepath.Abs(dstRaw)
	if err != nil {
		return "", fmt.Errorf("解析输出目录路径失败: %w", err)
	}
	absDst = filepath.Clean(absDst)

	qBits := req.QBits
	if req.Quantize {
		if qBits == 0 {
			qBits = 4
		}
		switch qBits {
		case 2, 3, 4, 5, 6, 8:
		default:
			return "", fmt.Errorf("不支持的量化位宽 %d（仅支持 2/3/4/5/6/8）", qBits)
		}
	}

	pythonPath, err := s.requireRuntimePython()
	if err != nil {
		return "", err
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return "", err
	}

	args := []string{"-m", "mlx_lm.convert", "--hf-path", absSrc, "--mlx-path", absDst}
	if req.Quantize {
		args = append(args, "-q", "--q-bits", strconv.Itoa(qBits))
	}

	repoID := strings.TrimSpace(req.RepoID)
	if repoID == "" {
		repoID = filepath.Base(absDst)
	}

	convCtx, cancel := context.WithCancel(ctx)
	title := "转换模型 " + repoID
	var taskID string
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindConvertMLX, title, cancel)
		if err != nil {
			cancel()
			return "", err
		}
	} else {
		taskID = "convert_mlx-" + newID()
	}

	runFn := s.processRunner()

	go func() {
		defer func() {
			cancel()
			if s.tasks != nil {
				s.tasks.ReleaseHeavy(taskID)
			}
		}()

		s.updateProgress(taskID, 0.05, "正在启动 mlx_lm.convert...")
		s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", pythonPath, strings.Join(args, " ")))

		var (
			mu       sync.Mutex
			captured []string
		)
		spec := task.ProcessSpec{
			Cmd:  pythonPath,
			Args: args,
			Env:  hfEnv,
		}
		runErr := runFn(convCtx, spec, func(stream, line string) {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" {
				return
			}
			mu.Lock()
			captured = appendTail(captured, trimmed, maxCapturedErrLines)
			mu.Unlock()
			s.logLine(taskID, stream, trimmed)
		})

		if errors.Is(runErr, context.Canceled) || convCtx.Err() != nil {
			s.logLine(taskID, "stderr", "模型转换已取消。")
			s.updateProgress(taskID, 0, "模型转换已取消")
			return
		}
		if runErr != nil {
			raw := strings.Join(captured, "\n")
			if raw != "" {
				raw = raw + "\n" + runErr.Error()
			} else {
				raw = runErr.Error()
			}
			appErr := errorsx.Translate(raw)
			s.logLine(taskID, "stderr", appErr.UserMessage)
			s.updateProgress(taskID, 0, "模型转换失败："+appErr.UserMessage)
			return
		}

		insp, inspErr := inspectModelDir(absDst, false)
		if inspErr != nil {
			s.logLine(taskID, "stderr", fmt.Sprintf("转换完成但输出目录校验失败: %v", inspErr))
			s.updateProgress(taskID, 0, "转换产物校验失败")
			return
		}
		if _, dbErr := s.upsertModelRecord(repoID, absDst, insp, SourceConverted); dbErr != nil {
			s.logLine(taskID, "stderr", fmt.Sprintf("转换完成但写入模型库失败: %v", dbErr))
			s.updateProgress(taskID, 0, "转换完成，登记失败")
			return
		}
		s.updateProgress(taskID, 1.0, "模型转换完成并已加入模型库")
		s.logLine(taskID, "stdout", fmt.Sprintf("模型「%s」转换完成并已登记。", repoID))
	}()

	return taskID, nil
}

func (s *Service) queryModelSize(ctx context.Context, pythonPath, helperScript string, hfEnv []string, repoID string, runFn func(context.Context, task.ProcessSpec, func(string, string)) error) (int64, error) {
	spec := task.ProcessSpec{
		Cmd:  pythonPath,
		Args: []string{helperScript, "info", "--repo-id", repoID},
		Env:  hfEnv,
	}
	var (
		mu         sync.Mutex
		totalBytes int64
		jsonErr    string
	)
	err := runFn(ctx, spec, func(stream, line string) {
		if stream != "stdout" {
			return
		}
		trimmed := strings.TrimSpace(line)
		var ev hfHelperEvent
		if json.Unmarshal([]byte(trimmed), &ev) != nil || ev.Event == "" {
			return
		}
		mu.Lock()
		switch ev.Event {
		case "done":
			totalBytes = ev.TotalBytes
		case "error":
			jsonErr = ev.Message
		}
		mu.Unlock()
	})
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return 0, err
	}
	if jsonErr != "" {
		return 0, s.translateErr(jsonErr)
	}
	if err != nil {
		return 0, err
	}
	return totalBytes, nil
}

func (s *Service) upsertModelRecord(repoID, absDir string, insp modelInspection, source string) (ModelRecord, error) {
	existing, err := s.listDBModels(context.Background())
	if err != nil {
		return ModelRecord{}, err
	}
	canon := canonicalPath(absDir)
	for _, prev := range existing {
		if canonicalPath(prev.LocalPath) == canon {
			if _, err := s.db.SQL().Exec(
				`UPDATE models SET repo_id = ?, model_type = ?, quant_bits = ?, size_bytes = ? WHERE id = ?`,
				repoID, insp.ModelType, insp.QuantBits, insp.SizeBytes, prev.ID,
			); err != nil {
				return ModelRecord{}, fmt.Errorf("更新模型记录失败: %w", err)
			}
			capInfo := InspectModelCapability(prev.LocalPath)
			prev.RepoID = repoID
			prev.ModelType = insp.ModelType
			prev.QuantBits = insp.QuantBits
			prev.SizeBytes = insp.SizeBytes
			prev.Format = DetectModelFormat(prev.LocalPath, repoID)
			prev.NativeGGUF = insp.NativeGGUF
			prev.Capability = capInfo.Capability
			prev.TTSModelType = capInfo.TTSModelType
			prev.TTSSpeakers = capInfo.TTSSpeakers
			return prev, nil
		}
	}

	capInfo := InspectModelCapability(absDir)
	rec := ModelRecord{
		ID:           newID(),
		RepoID:       repoID,
		LocalPath:    absDir,
		ModelType:    insp.ModelType,
		QuantBits:    insp.QuantBits,
		SizeBytes:    insp.SizeBytes,
		Source:       source,
		Format:       DetectModelFormat(absDir, repoID),
		NativeGGUF:   insp.NativeGGUF,
		Capability:   capInfo.Capability,
		TTSModelType: capInfo.TTSModelType,
		TTSSpeakers:  capInfo.TTSSpeakers,
		CreatedAt:    time.Now().Unix(),
	}
	if _, err := s.db.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		rec.ID, rec.RepoID, rec.LocalPath, rec.ModelType, rec.QuantBits, rec.SizeBytes, rec.Source, rec.CreatedAt,
	); err != nil {
		return ModelRecord{}, fmt.Errorf("写入模型记录失败: %w", err)
	}
	return rec, nil
}

func (s *Service) listDBModels(ctx context.Context) ([]ModelRecord, error) {
	rows, err := s.db.SQL().QueryContext(
		ctx,
		`SELECT id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at
		 FROM models
		 ORDER BY created_at DESC, id ASC`,
	)
	if err != nil {
		return nil, fmt.Errorf("查询模型列表失败: %w", err)
	}
	defer rows.Close()

	var out []ModelRecord
	for rows.Next() {
		var (
			rec       ModelRecord
			repoID    sql.NullString
			modelType sql.NullString
			quantBits sql.NullInt64
		)
		if err := rows.Scan(&rec.ID, &repoID, &rec.LocalPath, &modelType, &quantBits, &rec.SizeBytes, &rec.Source, &rec.CreatedAt); err != nil {
			return nil, fmt.Errorf("解析模型记录失败: %w", err)
		}
		rec.RepoID = repoID.String
		rec.ModelType = modelType.String
		if quantBits.Valid {
			rec.QuantBits = int(quantBits.Int64)
		}
		capInfo := InspectModelCapability(rec.LocalPath)
		rec.Format = DetectModelFormat(rec.LocalPath, rec.RepoID)
		rec.NativeGGUF = IsNativeGGUFModelType(rec.ModelType)
		rec.Capability = capInfo.Capability
		rec.TTSModelType = capInfo.TTSModelType
		rec.TTSSpeakers = capInfo.TTSSpeakers
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历模型列表失败: %w", err)
	}
	return out, nil
}

func (s *Service) backend() string {
	if s.backendFn != nil {
		return strings.ToLower(strings.TrimSpace(s.backendFn()))
	}
	if s.envSvc != nil {
		return strings.ToLower(strings.TrimSpace(s.envSvc.Backend()))
	}
	return "mlx"
}

func (s *Service) translateErr(raw string) errorsx.AppError {
	if s.backend() == "torch" {
		return errorsx.TranslateForOS("windows", raw)
	}
	return errorsx.Translate(raw)
}

func (s *Service) requireRuntimePython() (string, error) {
	if s.backend() != "torch" {
		if s.runtimePythonFn != nil {
			pyPath := s.runtimePythonFn()
			if !env.IsExecutableFileForOS(runtime.GOOS, pyPath) {
				return "", errorsx.New(
					"mlx_env_missing",
					"MLX 运行环境尚未就绪：请先前往「环境设置」完成 MLX 虚拟环境安装后重试。",
					"python not found or not executable: "+pyPath,
				)
			}
			return pyPath, nil
		}
		return s.requireMLXPython()
	}
	var pyPath string
	if s.runtimePythonFn != nil {
		pyPath = s.runtimePythonFn()
	} else if s.envSvc != nil {
		pyPath = s.envSvc.RuntimePythonPath()
	} else {
		pyPath = env.VenvPythonPathForOS(runtime.GOOS, s.paths.TorchVenvDir)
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

func (s *Service) requireMLXPython() (string, error) {
	var pyPath string
	if s.envSvc != nil {
		pyPath = s.envSvc.MLXPythonPath()
	} else {
		pyPath = filepath.Join(s.paths.MLXVenvDir, "bin", "python")
	}
	info, err := os.Stat(pyPath)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0o111 == 0 {
		return "", errorsx.New(
			"mlx_env_missing",
			"MLX 运行环境尚未就绪：请先前往「环境设置」完成 MLX 虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) ensureHFHelperScript() (string, error) {
	scriptPath := filepath.Join(s.paths.ScriptsDir, "hf_helper.py")
	if info, err := os.Stat(scriptPath); err == nil && info.Mode().IsRegular() {
		return scriptPath, nil
	}
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return "", fmt.Errorf("同步 hf_helper.py 失败: %w", err)
	}
	return scriptPath, nil
}

func (s *Service) buildHFEnv() ([]string, error) {
	if s.envSvc != nil {
		return s.envSvc.HFEnv()
	}
	endpoint := config.DefaultHFEndpoint
	if s.settings != nil {
		if cfg, err := s.settings.Load(); err == nil && strings.TrimSpace(cfg.HFEndpoint) != "" {
			endpoint = cfg.HFEndpoint
		}
	}
	envList := append([]string(nil), os.Environ()...)
	envList = append(envList, "HF_ENDPOINT="+endpoint, "HF_HUB_DISABLE_TELEMETRY=1", "HF_HUB_DISABLE_XET=1")
	if token, err := s.tokens.GetHFToken(); err == nil && strings.TrimSpace(token) != "" {
		envList = append(envList, "HF_TOKEN="+strings.TrimSpace(token))
	}
	return envList, nil
}

func (s *Service) isProtectedPath(cleanPath string) bool {
	var artifactsRoot string
	var extras []string
	if s.settings != nil {
		if cfg, err := s.settings.Load(); err == nil {
			artifactsRoot = cfg.ArtifactsRoot
			extras = append(extras, cfg.ArtifactsRoot)
			extras = append(extras, cfg.HFCacheDirs...)
		}
	}
	extras = append(
		extras,
		s.paths.RunsDir(artifactsRoot),
		s.paths.AdaptersDir(artifactsRoot),
		s.paths.ExportsDir(artifactsRoot),
		s.paths.DatasetsDir(artifactsRoot),
	)
	return s.paths.IsProtectedPath(cleanPath, extras...)
}

func (s *Service) hfCacheDirs() []string {
	if s.settings != nil {
		if cfg, err := s.settings.Load(); err == nil && len(cfg.HFCacheDirs) > 0 {
			return cfg.HFCacheDirs
		}
	}
	if strings.TrimSpace(s.paths.DefaultHFCacheDir) != "" {
		return []string{s.paths.DefaultHFCacheDir}
	}
	return nil
}

func (s *Service) primaryHFCacheDir() (string, error) {
	dirs := s.hfCacheDirs()
	if len(dirs) == 0 || strings.TrimSpace(dirs[0]) == "" {
		return "", errors.New("未配置 HF 模型缓存目录")
	}
	return filepath.Clean(strings.TrimSpace(dirs[0])), nil
}

func (s *Service) effectiveSearchTimeout() time.Duration {
	if s.searchTimeout > 0 {
		return s.searchTimeout
	}
	return defaultSearchTimeout
}

func hfEndpointFromEnv(envList []string) string {
	for _, entry := range envList {
		if strings.HasPrefix(entry, "HF_ENDPOINT=") {
			if val := strings.TrimSpace(strings.TrimPrefix(entry, "HF_ENDPOINT=")); val != "" {
				return val
			}
		}
	}
	return config.DefaultHFEndpoint
}

func formatSearchTimeout(d time.Duration) string {
	if d >= time.Second {
		return fmt.Sprintf("%d 秒", int(d/time.Second))
	}
	return d.String()
}

func (s *Service) processRunner() func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
	if s.runProcessFn != nil {
		return s.runProcessFn
	}
	return task.RunProcess
}

func (s *Service) sysmonReader() func(diskPath string) (sysmon.Snapshot, error) {
	if s.readSysmonFn != nil {
		return s.readSysmonFn
	}
	return sysmon.Read
}

func (s *Service) updateProgress(taskID string, progress float64, msg string) {
	if s.tasks != nil {
		s.tasks.UpdateProgress(taskID, progress, msg)
	}
}

func (s *Service) logLine(taskID, stream, line string) {
	if s.tasks != nil {
		s.tasks.AppendLog(taskID, stream, line)
	}
}

func estimateRemainingDownloadBytes(cacheDir, repoID string, totalBytes int64) int64 {
	if totalBytes <= 0 {
		return 0
	}
	remaining := totalBytes - existingBlobBytes(cacheDir, repoID)
	if remaining < 0 {
		return 0
	}
	return remaining
}

func existingBlobBytes(cacheDir, repoID string) int64 {
	trimmedRepo := strings.TrimSpace(repoID)
	if trimmedRepo == "" || strings.TrimSpace(cacheDir) == "" {
		return 0
	}
	repoFolder := "models--" + strings.ReplaceAll(trimmedRepo, "/", "--")
	blobsDir := filepath.Join(cacheDir, repoFolder, "blobs")
	entries, err := os.ReadDir(blobsDir)
	if err != nil {
		return 0
	}
	var total int64
	for _, entry := range entries {
		info, err := os.Stat(filepath.Join(blobsDir, entry.Name()))
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		total += info.Size()
	}
	return total
}

func removeTargetForModel(localPath, source string) string {
	cleaned := filepath.Clean(localPath)
	if source == SourceHFCache {
		// 若为 HF 缓存快照目录且不存在其他快照，删除整个 models--* 目录以回收 blobs 空间。
		snapsDir := filepath.Dir(cleaned)
		if filepath.Base(snapsDir) == "snapshots" {
			repoDir := filepath.Dir(snapsDir)
			if strings.HasPrefix(filepath.Base(repoDir), "models--") {
				entries, err := os.ReadDir(snapsDir)
				if err == nil && len(entries) <= 1 {
					return repoDir
				}
			}
		}
	}
	return cleaned
}

func formatDownloadProgress(downloaded, total int64, speed float64) string {
	dlStr := formatBytes(downloaded)
	speedStr := formatBytes(int64(speed)) + "/s"
	if total > 0 {
		if downloaded >= total {
			return fmt.Sprintf("正在校验/落盘（%s / %s，等待收尾…）", dlStr, formatBytes(total))
		}
		pct := float64(downloaded) * 100 / float64(total)
		if pct > 99.0 {
			pct = 99.0
		}
		return fmt.Sprintf("下载中 %.1f%%（%s / %s，%s）", pct, dlStr, formatBytes(total), speedStr)
	}
	return fmt.Sprintf("下载中 %s（%s）", dlStr, speedStr)
}

func formatBytes(b int64) string {
	if b < 0 {
		b = 0
	}
	const (
		kb = 1024
		mb = kb * 1024
		gb = mb * 1024
	)
	switch {
	case b >= gb:
		return fmt.Sprintf("%.2f GB", float64(b)/float64(gb))
	case b >= mb:
		return fmt.Sprintf("%.1f MB", float64(b)/float64(mb))
	case b >= kb:
		return fmt.Sprintf("%.1f KB", float64(b)/float64(kb))
	default:
		return fmt.Sprintf("%d B", b)
	}
}

func appendTail(lines []string, line string, maxLen int) []string {
	lines = append(lines, line)
	if len(lines) > maxLen {
		lines = lines[len(lines)-maxLen:]
	}
	return lines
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

func newID() string {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
