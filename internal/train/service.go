package train

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/model"
	"mlx-workbench/internal/task"
	"mlx-workbench/python"
)

const (
	// StatusRunning 表示训练任务正在运行中。
	StatusRunning = "running"
	// StatusCompleted 表示训练任务正常完成。
	StatusCompleted = "completed"
	// StatusStopped 表示训练任务被用户主动停止。
	StatusStopped = "stopped"
	// StatusFailed 表示训练任务异常退出。
	StatusFailed = "failed"

	stopTimeout         = 10 * time.Second
	maxCapturedErrLines = 80
)

var (
	reStepCheckpoint     = regexp.MustCompile(`^(\d+)_adapters\.safetensors$`)
	rePEFTStepCheckpoint = regexp.MustCompile(`^step-(\d+)$`)
)

// TrainingRunRecord 描述持久化在 SQLite training_runs 表中的训练任务记录。
type TrainingRunRecord struct {
	ID               string   `json:"id"`
	Name             string   `json:"name"`
	ParentRunID      string   `json:"parent_run_id"`
	ParentCheckpoint string   `json:"parent_checkpoint"`
	BaseModelID      string   `json:"base_model_id"`
	DatasetID        string   `json:"dataset_id"`
	AdapterDir       string   `json:"adapter_dir"`
	ConfigYAML       string   `json:"config_yaml"`
	Mode             string   `json:"mode"`
	Status           string   `json:"status"`
	BestValLoss      *float64 `json:"best_val_loss,omitempty"`
	FinalTrainLoss   *float64 `json:"final_train_loss,omitempty"`
	StartedAt        int64    `json:"started_at"`
	FinishedAt       *int64   `json:"finished_at,omitempty"`
	ErrorSummary     string   `json:"error_summary,omitempty"`
}

// Service 管理 LoRA/DoRA/QLoRA 微调任务生命周期、实时指标落库、错误翻译及分叉断点续训。
type Service struct {
	paths    config.Paths
	settings *config.Store
	db       *db.DB
	tasks    *task.Manager
	envSvc   *env.Service

	mu       sync.RWMutex
	onMetric func(runID string, pt MetricPoint)

	// 测试注入钩子，默认使用真实系统实现。
	backendFn       func() string
	detectEnvFn     func(ctx context.Context) (env.Status, error)
	runtimePythonFn func() string
	runProcessFn    func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error
}

// NewService 创建微调训练引擎服务实例。
func NewService(paths config.Paths, settings *config.Store, database *db.DB, tasks *task.Manager, envSvc *env.Service) *Service {
	return &Service{
		paths:        paths,
		settings:     settings,
		db:           database,
		tasks:        tasks,
		envSvc:       envSvc,
		runProcessFn: task.RunProcess,
	}
}

// SetOnMetric 注册实时训练指标回调（供上层桥接到 Wails train:metric 事件）；fn 可为 nil。
func (s *Service) SetOnMetric(fn func(runID string, pt MetricPoint)) {
	s.mu.Lock()
	s.onMetric = fn
	s.mu.Unlock()
}

// Start 启动一次微调训练重任务（KindTrain），返回新建的 runID。
// 若 cfg.ParentCheckpoint 或 cfg.ParentRunID 非空，则始终创建全新 runID 与全新 adapter_dir 实现分叉续训，
// 绝不覆盖父训练的检查点目录，并在 SQLite 记录 parent_run_id 与 parent_checkpoint。
func (s *Service) Start(ctx context.Context, cfg RunConfig) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	baseModelID := strings.TrimSpace(cfg.BaseModelID)
	datasetID := strings.TrimSpace(cfg.DatasetID)
	if baseModelID == "" {
		return "", errors.New("底座模型 ID 不能为空")
	}
	if datasetID == "" {
		return "", errors.New("数据集 ID 不能为空")
	}

	mode, err := normalizeMode(cfg.Mode)
	if err != nil {
		return "", err
	}
	cfg.Mode = mode

	if err := validateHyperparams(cfg); err != nil {
		return "", err
	}

	modelPath, modelLabel, repoID, err := s.lookupModel(baseModelID)
	if err != nil {
		return "", err
	}
	if capInfo := model.InspectModelCapability(modelPath); capInfo.Capability == model.CapabilityASR || capInfo.Capability == model.CapabilityTTS {
		return "", errorsx.New(
			"unsupported_model_capability",
			"所选模型为语音模型（ASR/TTS），暂不支持微调训练，请选择语言模型。",
			fmt.Sprintf("model_id=%s capability=%s repo_id=%s path=%s", baseModelID, capInfo.Capability, repoID, modelPath),
		)
	}
	dataDir, _, validCount, err := s.lookupDataset(datasetID)
	if err != nil {
		return "", err
	}
	if err := ensureValidSplitReady(datasetID, dataDir, validCount); err != nil {
		return "", err
	}

	backend := s.backend()
	isTorch := backend == "torch"

	var (
		pythonPath   string
		helperScript string
		provider     string
		gpuIndex     int
	)
	if isTorch {
		if model.DetectModelFormat(modelPath, repoID) == model.FormatMLX {
			return "", errorsx.New(
				"incompatible_model_format",
				"当前选中的是 MLX 专用格式模型，Windows PyTorch 后端不支持直接训练。请改选标准 Hugging Face（safetensors）模型。",
				fmt.Sprintf("model_id=%s repo_id=%s path=%s", baseModelID, repoID, modelPath),
			)
		}
		envStatus, err := s.detectEnv(ctx)
		if err != nil {
			return "", err
		}
		provider = strings.ToLower(strings.TrimSpace(cfg.Provider))
		if provider == "" {
			provider = strings.ToLower(strings.TrimSpace(envStatus.Provider))
		}
		if provider == "" {
			provider = "cpu"
		}
		caps := envStatus.Capabilities
		if provider != strings.ToLower(strings.TrimSpace(envStatus.Provider)) || caps.Provider == "" {
			caps = env.BuildCapabilities("windows", provider, false, envStatus.SelectedGPU)
		}
		if err := validateTorchModeCapability(provider, mode, caps); err != nil {
			return "", err
		}
		if envStatus.SelectedGPU != nil && envStatus.SelectedGPU.Index >= 0 {
			gpuIndex = envStatus.SelectedGPU.Index
		}
		pythonPath, err = s.requireRuntimePython(backend)
		if err != nil {
			return "", err
		}
		helperScript, err = s.ensureTorchTrainHelperScript()
		if err != nil {
			return "", err
		}
	} else {
		pythonPath, err = s.requireRuntimePython(backend)
		if err != nil {
			return "", err
		}
	}

	parentRunID := strings.TrimSpace(cfg.ParentRunID)
	parentCheckpoint := strings.TrimSpace(cfg.ParentCheckpoint)
	var parentAdapterDir string
	if parentRunID != "" {
		parentAdapterDir, err = s.lookupRunAdapterDir(parentRunID)
		if err != nil {
			return "", err
		}
		if parentCheckpoint == "" {
			best, err := findBestCheckpoint(parentAdapterDir)
			if err != nil {
				return "", fmt.Errorf("解析父训练检查点失败: %w", err)
			}
			if best == "" {
				return "", errors.New("父训练目录中未找到可用于续训的检查点文件")
			}
			resolved, err := resolveCheckpointPath(parentAdapterDir, best)
			if err != nil {
				return "", fmt.Errorf("解析父训练检查点失败: %w", err)
			}
			parentCheckpoint = resolved
		} else if !filepath.IsAbs(parentCheckpoint) {
			resolved, err := resolveCheckpointPath(parentAdapterDir, parentCheckpoint)
			if err != nil {
				return "", fmt.Errorf("解析父训练检查点失败: %w", err)
			}
			parentCheckpoint = resolved
		}
	}
	if parentCheckpoint != "" {
		absCkpt, err := filepath.Abs(parentCheckpoint)
		if err != nil {
			return "", fmt.Errorf("解析续训检查点路径失败: %w", err)
		}
		absCkpt = filepath.Clean(absCkpt)
		fi, err := os.Stat(absCkpt)
		if err != nil {
			return "", fmt.Errorf("续训检查点路径不存在或不可访问: %s", absCkpt)
		}
		if isTorch {
			if !isPEFTCheckpointDir(absCkpt) {
				return "", fmt.Errorf("PyTorch 续训检查点必须为包含 adapter_config.json 与 adapter_model.safetensors/bin 的目录: %s", absCkpt)
			}
		} else if fi.IsDir() {
			return "", fmt.Errorf("续训检查点路径必须为权重文件而非目录: %s", absCkpt)
		}
		parentCheckpoint = absCkpt
	}
	cfg.ParentRunID = parentRunID
	cfg.ParentCheckpoint = parentCheckpoint

	// 始终生成全新 runID 与全新 adapter_dir，保证分叉续训绝不覆盖父目录。
	runID := newID()
	runsRoot := s.paths.RunsDir(s.artifactsRoot())
	runDir := filepath.Join(runsRoot, runID)
	adapterDir := filepath.Join(runDir, "adapters")
	if parentAdapterDir != "" && filepath.Clean(adapterDir) == filepath.Clean(parentAdapterDir) {
		return "", errors.New("续训输出目录与父训练目录冲突，已阻止覆盖")
	}

	runName := strings.TrimSpace(cfg.Name)
	if runName == "" {
		base := filepath.Base(modelLabel)
		if base == "." || base == "/" || base == "" {
			base = runID[:8]
		}
		runName = fmt.Sprintf("%s-%s", base, mode)
	}
	cfg.Name = runName

	var (
		configBytes []byte
		configPath  string
		configLabel string
	)
	if isTorch {
		cfg.Provider = provider
		configBytes, err = BuildTorchConfigJSON(cfg, modelPath, dataDir, adapterDir, parentCheckpoint, provider, gpuIndex)
		if err != nil {
			return "", err
		}
		configPath = filepath.Join(adapterDir, "train_config.json")
		configLabel = "train_config.json"
	} else {
		configBytes, err = BuildYAML(modelPath, dataDir, adapterDir, cfg)
		if err != nil {
			return "", err
		}
		configPath = filepath.Join(runDir, "config.yaml")
		configLabel = "config.yaml"
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return "", err
	}

	trainCtx, cancel := context.WithCancel(ctx)
	var taskID string
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindTrain, "训练 "+runName, cancel)
		if err != nil {
			cancel()
			return "", err
		}
	} else {
		taskID = "train-" + runID
	}

	cleanupOnErr := true
	defer func() {
		if cleanupOnErr {
			cancel()
			if s.tasks != nil {
				s.tasks.ReleaseHeavy(taskID)
			}
			_ = os.RemoveAll(runDir)
		}
	}()

	if err := os.MkdirAll(adapterDir, 0o755); err != nil {
		return "", fmt.Errorf("创建训练输出目录失败: %w", err)
	}
	if err := os.WriteFile(configPath, configBytes, 0o644); err != nil {
		return "", fmt.Errorf("写入训练配置 %s 失败: %w", configLabel, err)
	}

	now := time.Now().Unix()
	if _, err := s.db.SQL().Exec(
		`INSERT INTO training_runs (
			id, name, parent_run_id, parent_checkpoint, base_model_id, dataset_id,
			adapter_dir, config_yaml, mode, status, started_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		runID,
		runName,
		nullIfEmpty(parentRunID),
		nullIfEmpty(parentCheckpoint),
		baseModelID,
		datasetID,
		adapterDir,
		string(configBytes),
		mode,
		StatusRunning,
		now,
	); err != nil {
		return "", fmt.Errorf("写入训练记录失败: %w", err)
	}
	cleanupOnErr = false

	runFn := s.processRunner()
	totalIters := cfg.Iters

	go func() {
		defer func() {
			cancel()
			if s.tasks != nil {
				s.tasks.ReleaseHeavy(taskID)
			}
		}()

		var (
			mu             sync.Mutex
			captured       []string
			bestValLoss    *float64
			finalTrainLoss *float64
			jsonErr        string
			hasErrEvent    bool
		)

		recordMetric := func(pt MetricPoint) {
			if pt.TS <= 0 {
				pt.TS = time.Now().Unix()
			}
			if err := s.insertMetric(runID, pt); err != nil {
				s.logLine(taskID, "stderr", fmt.Sprintf("记录训练指标失败: %v", err))
			}

			mu.Lock()
			if pt.Split == "val" {
				if bestValLoss == nil || pt.Loss < *bestValLoss {
					v := pt.Loss
					bestValLoss = &v
				}
			} else {
				v := pt.Loss
				finalTrainLoss = &v
			}
			mu.Unlock()

			progress := float64(pt.Step) / float64(totalIters)
			if progress < 0 {
				progress = 0
			} else if progress > 1 {
				progress = 1
			}
			msg := fmt.Sprintf("Iter %d/%d · %s loss %.4f", pt.Step, totalIters, pt.Split, pt.Loss)
			s.updateProgress(taskID, progress, msg)
			s.emitMetric(runID, pt)
		}

		var spec task.ProcessSpec
		if isTorch {
			s.updateProgress(taskID, 0.01, "正在启动 PyTorch/PEFT 训练...")
			s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s --config %s", pythonPath, helperScript, configPath))
			spec = task.ProcessSpec{
				Cmd:  pythonPath,
				Args: []string{helperScript, "--config", configPath},
				Dir:  runDir,
				Env:  hfEnv,
			}
		} else {
			s.updateProgress(taskID, 0.01, "正在启动 mlx_lm lora...")
			s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s -m mlx_lm lora -c %s", pythonPath, configPath))
			spec = task.ProcessSpec{
				Cmd:  pythonPath,
				Args: []string{"-m", "mlx_lm", "lora", "-c", configPath},
				Dir:  runDir,
				Env:  hfEnv,
			}
		}

		runErr := runFn(trainCtx, spec, func(stream, line string) {
			cleanLine := reANSI.ReplaceAllString(line, "")
			displayLine := strings.TrimRight(cleanLine, " \t\r\n")
			trimmed := strings.TrimSpace(cleanLine)

			if isTorch {
				if stream == "stdout" {
					if ev, ok := ParseJSONEventLine(line); ok {
						switch ev.Event {
						case "init":
							s.logLine(taskID, "stdout", fmt.Sprintf("已初始化训练环境：backend=%s device=%s dtype=%s trainable_params=%d", ev.Provider, ev.Device, ev.DType, ev.TrainableParams))
						case "metric":
							s.logLine(taskID, "stdout", fmt.Sprintf("step=%d split=%s loss=%.4f lr=%.3e peak_mem=%.2fGB", ev.Metric.Step, ev.Metric.Split, ev.Metric.Loss, ev.Metric.LR, ev.Metric.PeakMemGB))
							recordMetric(ev.Metric)
						case "saved":
							s.logLine(taskID, "stdout", fmt.Sprintf("已保存检查点：step %d -> %s", ev.Step, ev.Path))
						case "warning":
							s.logLine(taskID, "stderr", ev.Message)
						case "done":
							s.logLine(taskID, "stdout", fmt.Sprintf("训练完成：final_step=%d best_val_loss=%.4f", ev.FinalStep, ev.BestValLoss))
						case "error":
							msg := strings.TrimSpace(ev.Message)
							if msg == "" {
								msg = strings.TrimSpace(ev.Code)
							}
							if msg == "" {
								msg = "未知训练错误"
							}
							mu.Lock()
							hasErrEvent = true
							jsonErr = msg
							mu.Unlock()
							s.logLine(taskID, "stderr", msg)
						}
						return
					}
				}
				// 仅将 stderr 与非结构化 stdout（如原始 traceback）写入错误尾部缓存，避免 JSON 指标事件挤掉真实报错。
				if trimmed != "" {
					mu.Lock()
					captured = appendTail(captured, trimmed, maxCapturedErrLines)
					mu.Unlock()
					s.logLine(taskID, stream, displayLine)
				}
				return
			}

			if trimmed != "" {
				mu.Lock()
				captured = appendTail(captured, trimmed, maxCapturedErrLines)
				mu.Unlock()
				s.logLine(taskID, stream, displayLine)
			}
			pt, ok := ParseMetricLine(line)
			if !ok {
				return
			}
			recordMetric(pt)
		})

		mu.Lock()
		finalBestVal := bestValLoss
		finalTrain := finalTrainLoss
		errLines := append([]string(nil), captured...)
		errEventMsg := jsonErr
		errEventSeen := hasErrEvent
		mu.Unlock()

		// 无论完成、停止还是失败，均扫描并登记已落盘的检查点文件。
		if regErr := s.registerAdapters(runID, baseModelID, runName, adapterDir); regErr != nil {
			s.logLine(taskID, "stderr", fmt.Sprintf("自动登记 Adapter 失败: %v", regErr))
		}

		finishedAt := time.Now().Unix()
		switch {
		case errors.Is(runErr, context.Canceled) || trainCtx.Err() != nil:
			s.finalizeRun(runID, StatusStopped, finalBestVal, finalTrain, finishedAt, "")
			s.logLine(taskID, "stderr", "训练任务已停止，已保留并扫描已保存的检查点。")
			s.updateProgress(taskID, 0, "训练已停止")
		case runErr != nil || errEventSeen || errEventMsg != "":
			raw := errEventMsg
			tail := strings.Join(errLines, "\n")
			if raw != "" && tail != "" {
				raw = raw + "\n" + tail
			} else if raw == "" {
				raw = tail
			}
			if runErr != nil {
				if raw != "" {
					raw = raw + "\n" + runErr.Error()
				} else {
					raw = runErr.Error()
				}
			}
			var appErr errorsx.AppError
			if isTorch {
				appErr = errorsx.TranslateForOS("windows", raw)
			} else {
				appErr = errorsx.Translate(raw)
			}
			s.finalizeRun(runID, StatusFailed, finalBestVal, finalTrain, finishedAt, appErr.UserMessage)
			s.logLine(taskID, "stderr", appErr.UserMessage)
			s.updateProgress(taskID, 0, "训练失败："+appErr.UserMessage)
		default:
			s.finalizeRun(runID, StatusCompleted, finalBestVal, finalTrain, finishedAt, "")
			s.updateProgress(taskID, 1.0, "训练完成并已登记 Adapter")
			s.logLine(taskID, "stdout", fmt.Sprintf("训练任务「%s」完成。", runName))
		}
	}()

	return runID, nil
}

// Stop 停止当前正在运行的训练重任务（仅当全局活跃重任务为 KindTrain 时生效）。
func (s *Service) Stop() error {
	if s.tasks == nil {
		return nil
	}
	active := s.tasks.Active()
	if active == nil || active.Kind != task.KindTrain {
		return nil
	}
	return s.tasks.StopActive(stopTimeout)
}

// ListRuns 按开始时间倒序返回全部训练任务记录。
func (s *Service) ListRuns() ([]TrainingRunRecord, error) {
	rows, err := s.db.SQL().Query(
		`SELECT id, name, parent_run_id, parent_checkpoint, base_model_id, dataset_id,
		        adapter_dir, config_yaml, mode, status, best_val_loss, final_train_loss,
		        started_at, finished_at, error_summary
		 FROM training_runs
		 ORDER BY started_at DESC, id DESC`,
	)
	if err != nil {
		return nil, fmt.Errorf("查询训练记录失败: %w", err)
	}
	defer rows.Close()

	out := make([]TrainingRunRecord, 0)
	for rows.Next() {
		var (
			rec            TrainingRunRecord
			parentRunID    sql.NullString
			parentCkpt     sql.NullString
			baseModelID    sql.NullString
			datasetID      sql.NullString
			bestValLoss    sql.NullFloat64
			finalTrainLoss sql.NullFloat64
			finishedAt     sql.NullInt64
			errorSummary   sql.NullString
		)
		if err := rows.Scan(
			&rec.ID,
			&rec.Name,
			&parentRunID,
			&parentCkpt,
			&baseModelID,
			&datasetID,
			&rec.AdapterDir,
			&rec.ConfigYAML,
			&rec.Mode,
			&rec.Status,
			&bestValLoss,
			&finalTrainLoss,
			&rec.StartedAt,
			&finishedAt,
			&errorSummary,
		); err != nil {
			return nil, fmt.Errorf("解析训练记录失败: %w", err)
		}
		rec.ParentRunID = parentRunID.String
		rec.ParentCheckpoint = parentCkpt.String
		rec.BaseModelID = baseModelID.String
		rec.DatasetID = datasetID.String
		rec.ErrorSummary = errorSummary.String
		if bestValLoss.Valid {
			v := bestValLoss.Float64
			rec.BestValLoss = &v
		}
		if finalTrainLoss.Valid {
			v := finalTrainLoss.Float64
			rec.FinalTrainLoss = &v
		}
		if finishedAt.Valid {
			v := finishedAt.Int64
			rec.FinishedAt = &v
		}
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历训练记录失败: %w", err)
	}
	return out, nil
}

// GetMetrics 按 step 升序返回指定训练任务的全部指标点。
func (s *Service) GetMetrics(runID string) ([]MetricPoint, error) {
	trimmed := strings.TrimSpace(runID)
	if trimmed == "" {
		return nil, errors.New("训练任务 ID 不能为空")
	}
	rows, err := s.db.SQL().Query(
		`SELECT step, split, loss, lr, it_per_sec, tok_per_sec, peak_mem_gb, COALESCE(ts, 0)
		 FROM training_metrics
		 WHERE run_id = ?
		 ORDER BY step ASC, id ASC`,
		trimmed,
	)
	if err != nil {
		return nil, fmt.Errorf("查询训练指标失败: %w", err)
	}
	defer rows.Close()

	out := make([]MetricPoint, 0)
	for rows.Next() {
		var (
			pt      MetricPoint
			lr      sql.NullFloat64
			itSec   sql.NullFloat64
			tokSec  sql.NullFloat64
			peakMem sql.NullFloat64
		)
		if err := rows.Scan(&pt.Step, &pt.Split, &pt.Loss, &lr, &itSec, &tokSec, &peakMem, &pt.TS); err != nil {
			return nil, fmt.Errorf("解析训练指标失败: %w", err)
		}
		pt.LR = lr.Float64
		pt.ItPerSec = itSec.Float64
		pt.TokPerSec = tokSec.Float64
		pt.PeakMemGB = peakMem.Float64
		out = append(out, pt)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历训练指标失败: %w", err)
	}
	return out, nil
}

// DeleteRun 删除指定训练任务记录（级联清理 training_metrics），可选同时删除其运行目录。
func (s *Service) DeleteRun(runID string, deleteFiles bool) error {
	trimmed := strings.TrimSpace(runID)
	if trimmed == "" {
		return errors.New("训练任务 ID 不能为空")
	}

	var adapterDir, status string
	err := s.db.SQL().QueryRow(
		`SELECT adapter_dir, status FROM training_runs WHERE id = ?`,
		trimmed,
	).Scan(&adapterDir, &status)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return fmt.Errorf("未找到训练任务: %s", trimmed)
		}
		return fmt.Errorf("查询训练任务失败: %w", err)
	}
	if status == StatusRunning {
		return errors.New("该训练任务正在运行，请先停止后再删除")
	}

	var targetDir string
	if deleteFiles && strings.TrimSpace(adapterDir) != "" {
		targetDir = filepath.Clean(adapterDir)
		if filepath.Base(targetDir) == "adapters" {
			targetDir = filepath.Dir(targetDir)
		}
		currentRunsRoot := s.paths.RunsDir(s.artifactsRoot())
		defaultRunsRoot := s.paths.RunsDir(s.paths.DefaultArtifactsDir)
		if !isDirectChildOf(targetDir, currentRunsRoot) && !isDirectChildOf(targetDir, defaultRunsRoot) {
			return errorsx.New(
				"invalid_path",
				"拒绝删除受管 runs 目录之外的训练输出路径。",
				fmt.Sprintf("target=%s allowed=[%s, %s]", targetDir, currentRunsRoot, defaultRunsRoot),
			)
		}
		if err := os.RemoveAll(targetDir); err != nil {
			return fmt.Errorf("删除训练输出目录失败: %w", err)
		}
	}

	tx, err := s.db.SQL().Begin()
	if err != nil {
		return fmt.Errorf("开启删除事务失败: %w", err)
	}
	if deleteFiles && strings.TrimSpace(adapterDir) != "" {
		if _, err := tx.Exec(`DELETE FROM adapters WHERE adapter_path = ?`, adapterDir); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("删除关联 Adapter 记录失败: %w", err)
		}
	}
	if _, err := tx.Exec(`DELETE FROM training_runs WHERE id = ?`, trimmed); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("删除训练记录失败: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("提交删除事务失败: %w", err)
	}
	return nil
}

func isDirectChildOf(child, parent string) bool {
	cleanChild := filepath.Clean(child)
	cleanParent := filepath.Clean(parent)
	if cleanParent == "" || cleanParent == "." || cleanParent == "/" {
		return false
	}
	rel, err := filepath.Rel(cleanParent, cleanChild)
	if err != nil || rel == "." || rel == ".." || filepath.IsAbs(rel) || strings.Contains(rel, string(filepath.Separator)) {
		return false
	}
	return true
}

func (s *Service) lookupModel(modelID string) (localPath, label, repoID string, err error) {
	var rawRepoID sql.NullString
	err = s.db.SQL().QueryRow(
		`SELECT local_path, repo_id FROM models WHERE id = ?`,
		modelID,
	).Scan(&localPath, &rawRepoID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", "", "", fmt.Errorf("未找到底座模型记录: %s", modelID)
		}
		return "", "", "", fmt.Errorf("查询底座模型失败: %w", err)
	}
	repoID = strings.TrimSpace(rawRepoID.String)
	label = repoID
	if label == "" {
		label = localPath
	}
	return localPath, label, repoID, nil
}

func (s *Service) lookupDataset(datasetID string) (dirPath, name string, validCount int, err error) {
	err = s.db.SQL().QueryRow(
		`SELECT dir_path, name, valid_count FROM datasets WHERE id = ?`,
		datasetID,
	).Scan(&dirPath, &name, &validCount)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", "", 0, fmt.Errorf("未找到数据集记录: %s", datasetID)
		}
		return "", "", 0, fmt.Errorf("查询数据集失败: %w", err)
	}
	return dirPath, name, validCount, nil
}

func ensureValidSplitReady(datasetID, dataDir string, validCount int) error {
	const msg = "当前数据集没有验证样本（valid.jsonl 为空），请至少再补充 1 条样本并生成新版本数据集后再开始训练。"
	if validCount <= 0 {
		return errorsx.New("dataset_no_valid_samples", msg, fmt.Sprintf("dataset=%s valid_count=%d", datasetID, validCount))
	}
	validPath := filepath.Join(dataDir, "valid.jsonl")
	info, err := os.Stat(validPath)
	if err != nil || info.IsDir() {
		return nil
	}
	raw, err := os.ReadFile(validPath)
	if err != nil {
		return nil
	}
	if strings.TrimSpace(string(raw)) == "" {
		return errorsx.New("dataset_no_valid_samples", msg, fmt.Sprintf("dataset=%s path=%s empty", datasetID, validPath))
	}
	return nil
}

func (s *Service) lookupRunAdapterDir(runID string) (string, error) {
	var adapterDir string
	err := s.db.SQL().QueryRow(
		`SELECT adapter_dir FROM training_runs WHERE id = ?`,
		runID,
	).Scan(&adapterDir)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", fmt.Errorf("未找到父训练任务记录: %s", runID)
		}
		return "", fmt.Errorf("查询父训练任务失败: %w", err)
	}
	return adapterDir, nil
}

func (s *Service) insertMetric(runID string, pt MetricPoint) error {
	ts := pt.TS
	if ts <= 0 {
		ts = time.Now().Unix()
	}
	_, err := s.db.SQL().Exec(
		`INSERT INTO training_metrics (run_id, step, split, loss, lr, it_per_sec, tok_per_sec, peak_mem_gb, ts)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		runID,
		pt.Step,
		pt.Split,
		pt.Loss,
		nullIfZero(pt.LR),
		nullIfZero(pt.ItPerSec),
		nullIfZero(pt.TokPerSec),
		nullIfZero(pt.PeakMemGB),
		ts,
	)
	return err
}

func (s *Service) finalizeRun(runID, status string, bestValLoss, finalTrainLoss *float64, finishedAt int64, errSummary string) {
	var valArg, trainArg any
	if bestValLoss != nil {
		valArg = *bestValLoss
	}
	if finalTrainLoss != nil {
		trainArg = *finalTrainLoss
	}
	_, _ = s.db.SQL().Exec(
		`UPDATE training_runs
		 SET status = ?, best_val_loss = ?, final_train_loss = ?, finished_at = ?, error_summary = ?
		 WHERE id = ?`,
		status,
		valArg,
		trainArg,
		finishedAt,
		nullIfEmpty(errSummary),
		runID,
	)
}

func (s *Service) registerAdapters(runID, baseModelID, name, adapterDir string) error {
	bestCkpt, err := findBestCheckpoint(adapterDir)
	if err != nil {
		return err
	}
	if bestCkpt == "" {
		return nil
	}
	_, err = s.db.SQL().Exec(
		`INSERT INTO adapters (id, name, run_id, base_model_id, adapter_path, best_checkpoint, notes, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT(adapter_path) DO UPDATE SET
		   run_id = excluded.run_id,
		   base_model_id = excluded.base_model_id,
		   best_checkpoint = excluded.best_checkpoint`,
		newID(),
		name,
		runID,
		nullIfEmpty(baseModelID),
		adapterDir,
		bestCkpt,
		"",
		time.Now().Unix(),
	)
	return err
}

func findBestCheckpoint(adapterDir string) (string, error) {
	entries, err := os.ReadDir(adapterDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		return "", err
	}
	hasFinal := false
	bestStep := -1
	bestFile := ""
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		isFinal := name == "adapters.safetensors"
		var (
			step    int
			isCkpt  bool
		)
		if !isFinal {
			if m := reStepCheckpoint.FindStringSubmatch(name); len(m) == 2 {
				if parsed, convErr := strconv.Atoi(m[1]); convErr == nil {
					step = parsed
					isCkpt = true
				}
			}
		}
		if !isFinal && !isCkpt {
			continue
		}
		// 跳过非常规文件与 0 字节截断文件，避免空权重遮蔽有效检查点。
		info, statErr := os.Stat(filepath.Join(adapterDir, name))
		if statErr != nil || !info.Mode().IsRegular() || info.Size() <= 0 {
			continue
		}
		if isFinal {
			hasFinal = true
			continue
		}
		if step > bestStep {
			bestStep = step
			bestFile = name
		}
	}
	if hasFinal {
		return "adapters.safetensors", nil
	}
	if bestFile != "" {
		return bestFile, nil
	}

	// 兼容 PyTorch/PEFT 检查点目录布局：checkpoints/step-<N>/ 或根目录 adapter_model.*。
	ckptsDir := filepath.Join(adapterDir, "checkpoints")
	if ckptEntries, readErr := os.ReadDir(ckptsDir); readErr == nil {
		bestPEFTStep := -1
		bestPEFTName := ""
		for _, entry := range ckptEntries {
			if !entry.IsDir() {
				continue
			}
			m := rePEFTStepCheckpoint.FindStringSubmatch(entry.Name())
			if len(m) != 2 {
				continue
			}
			step, convErr := strconv.Atoi(m[1])
			if convErr != nil {
				continue
			}
			if !isPEFTCheckpointDir(filepath.Join(ckptsDir, entry.Name())) {
				continue
			}
			if step > bestPEFTStep {
				bestPEFTStep = step
				bestPEFTName = entry.Name()
			}
		}
		if bestPEFTName != "" {
			return path.Join("checkpoints", bestPEFTName), nil
		}
	}
	if isPEFTCheckpointDir(adapterDir) {
		if isNonEmptyRegularFile(filepath.Join(adapterDir, "adapter_model.safetensors")) {
			return "adapter_model.safetensors", nil
		}
		return "adapter_model.bin", nil
	}
	return "", nil
}

// resolveCheckpointPath 将检查点相对名（支持 MLX `^(\d+)_adapters\.safetensors$` / `adapters.safetensors`
// 以及 PEFT `checkpoints/step-<N>` / 根目录 `adapter_model.*`）解析为绝对磁盘路径。
func resolveCheckpointPath(adapterDir, checkpoint string) (string, error) {
	trimmed := strings.TrimSpace(checkpoint)
	if trimmed == "" {
		return "", errors.New("检查点标识不能为空")
	}
	if filepath.IsAbs(trimmed) {
		return filepath.Clean(trimmed), nil
	}
	norm := strings.TrimPrefix(path.Clean(filepath.ToSlash(trimmed)), "./")
	if norm == "" || norm == "." || norm == ".." || strings.HasPrefix(norm, "../") {
		return "", fmt.Errorf("非法的检查点路径: %s", checkpoint)
	}
	if norm == "adapters.safetensors" || reStepCheckpoint.MatchString(norm) {
		return filepath.Join(adapterDir, norm), nil
	}
	if strings.HasPrefix(norm, "checkpoints/") {
		base := path.Base(norm)
		if path.Dir(norm) == "checkpoints" && rePEFTStepCheckpoint.MatchString(base) {
			return filepath.Join(adapterDir, filepath.FromSlash(norm)), nil
		}
	}
	if norm == "adapter_model.safetensors" || norm == "adapter_model.bin" {
		return filepath.Clean(adapterDir), nil
	}
	return "", fmt.Errorf("不支持的检查点格式: %s", checkpoint)
}

func isPEFTCheckpointDir(dir string) bool {
	info, err := os.Stat(dir)
	if err != nil || !info.IsDir() {
		return false
	}
	if !isNonEmptyRegularFile(filepath.Join(dir, "adapter_config.json")) {
		return false
	}
	return isNonEmptyRegularFile(filepath.Join(dir, "adapter_model.safetensors")) ||
		isNonEmptyRegularFile(filepath.Join(dir, "adapter_model.bin"))
}

func isNonEmptyRegularFile(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

func validateTorchModeCapability(provider, mode string, caps env.BackendCapabilities) error {
	switch mode {
	case ModeLoRA:
		if !caps.SupportsLoRA {
			return errorsx.New(
				"unsupported_mode",
				fmt.Sprintf("当前 %s 后端不支持 LoRA 模式。", strings.ToUpper(provider)),
				fmt.Sprintf("provider=%s mode=%s", provider, mode),
			)
		}
	case ModeDoRA:
		if !caps.SupportsDoRA {
			return errorsx.New(
				"unsupported_mode",
				fmt.Sprintf("当前 %s 后端不支持 DoRA 模式，请改用 LoRA。", strings.ToUpper(provider)),
				fmt.Sprintf("provider=%s mode=%s", provider, mode),
			)
		}
	case ModeQLoRA:
		if !caps.SupportsQLoRA {
			return errorsx.New(
				"unsupported_mode",
				fmt.Sprintf("当前 %s 后端不支持 QLoRA 模式，请改用 LoRA。", strings.ToUpper(provider)),
				fmt.Sprintf("provider=%s mode=%s", provider, mode),
			)
		}
	}
	return nil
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

func (s *Service) detectEnv(ctx context.Context) (env.Status, error) {
	if s.detectEnvFn != nil {
		return s.detectEnvFn(ctx)
	}
	if s.envSvc != nil {
		return s.envSvc.Detect(ctx)
	}
	return env.Status{
		Backend:      "torch",
		Provider:     "cpu",
		Capabilities: env.BuildCapabilities("windows", "cpu", false, nil),
	}, nil
}

func (s *Service) ensureTorchTrainHelperScript() (string, error) {
	scriptPath := filepath.Join(s.paths.ScriptsDir, "torch_train_helper.py")
	if info, err := os.Stat(scriptPath); err == nil && info.Mode().IsRegular() {
		return scriptPath, nil
	}
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return "", fmt.Errorf("同步 torch_train_helper.py 失败: %w", err)
	}
	return scriptPath, nil
}

func (s *Service) requireRuntimePython(backend string) (string, error) {
	if backend != "torch" {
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

func (s *Service) buildHFEnv() ([]string, error) {
	if s.envSvc != nil {
		return s.envSvc.HFEnv()
	}
	return append([]string(nil), os.Environ()...), nil
}

func (s *Service) artifactsRoot() string {
	if s.settings != nil {
		if cfg, err := s.settings.Load(); err == nil {
			return cfg.ArtifactsRoot
		}
	}
	return ""
}

func (s *Service) processRunner() func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
	if s.runProcessFn != nil {
		return s.runProcessFn
	}
	return task.RunProcess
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

func (s *Service) emitMetric(runID string, pt MetricPoint) {
	s.mu.RLock()
	fn := s.onMetric
	s.mu.RUnlock()
	if fn != nil {
		fn(runID, pt)
	}
}

func appendTail(lines []string, line string, maxLen int) []string {
	lines = append(lines, line)
	if len(lines) > maxLen {
		lines = lines[len(lines)-maxLen:]
	}
	return lines
}

func nullIfEmpty(s string) any {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	return s
}

func nullIfZero(v float64) any {
	if v == 0 {
		return nil
	}
	return v
}

func newID() string {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
