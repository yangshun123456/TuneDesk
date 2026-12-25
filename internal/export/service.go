package export

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/adapter"
	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
	"mlx-workbench/python"
)

const (
	defaultNativeGGUFName = "ggml-model-f16.gguf"
	maxCapturedErrLines   = 80
)

var (
	reSafeName        = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)
	reProgressPercent = regexp.MustCompile(`(?i)(\d{1,3}(?:\.\d+)?)\s*%`)
	reOllamaModelName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:/-]*$`)
)

// ExportRequest 描述一次 GGUF 导出任务的输入参数。
type ExportRequest struct {
	BaseModelID string       `json:"base_model_id"`
	AdapterID   string       `json:"adapter_id"`
	Checkpoint  string       `json:"checkpoint"`
	Target      TargetFormat `json:"target"`
	OutputName  string       `json:"output_name"`
	OutputDir   string       `json:"output_dir"`
	CleanupTemp bool         `json:"cleanup_temp"`
}

// ExportJobRecord 描述 export_jobs 表中的一条 GGUF 导出记录。
type ExportJobRecord struct {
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

type modelMeta struct {
	ID        string
	LocalPath string
	RepoID    string
	ModelType string
	QuantBits int
	SizeBytes int64
}

type adapterMeta struct {
	ID             string
	Name           string
	AdapterPath    string
	BestCheckpoint string
}

// Service 管理 GGUF 导出预检、双路径导出流水线、临时文件清理、Modelfile 生成与 Ollama 导入。
type Service struct {
	paths    config.Paths
	settings *config.Store
	db       *db.DB
	tasks    *task.Manager
	envSvc   *env.Service

	// 测试注入钩子，默认使用真实系统实现。
	runProcessFn    func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error
	freeDiskFn      func(path string) (int64, error)
	detectEnvFn     func(ctx context.Context) (env.Status, error)
	lookPathFn      func(file string) (string, error)
	backendFn       func() string
	runtimePythonFn func() string
}

type fuseHelperEvent struct {
	Event    string  `json:"event"`
	Progress float64 `json:"progress"`
	Message  string  `json:"message"`
}

// NewService 创建 GGUF 导出服务实例。
func NewService(paths config.Paths, settings *config.Store, database *db.DB, tasks *task.Manager, envSvc *env.Service) *Service {
	return &Service{
		paths:        paths,
		settings:     settings,
		db:           database,
		tasks:        tasks,
		envSvc:       envSvc,
		runProcessFn: task.RunProcess,
		freeDiskFn:   defaultFreeDisk,
		lookPathFn:   exec.LookPath,
	}
}

// PreviewPlan 预览导出路由、依赖缺失提示、峰值空间估算及当前磁盘空间警告。
func (s *Service) PreviewPlan(req ExportRequest) (Plan, error) {
	base, err := s.lookupModel(strings.TrimSpace(req.BaseModelID))
	if err != nil {
		return Plan{}, err
	}
	target, err := parseTargetFormat(req.Target)
	if err != nil {
		return Plan{}, err
	}
	if adapterID := strings.TrimSpace(req.AdapterID); adapterID != "" {
		if _, err := s.lookupAdapter(adapterID); err != nil {
			return Plan{}, err
		}
	}

	st, err := s.detectEnv(context.Background())
	if err != nil {
		return Plan{}, err
	}
	llamaReady := isLlamaReadyForTarget(st, target)
	backend := s.backendFromStatus(st)
	plan := BuildPlanForBackend(backend, base.ModelType, base.QuantBits, base.SizeBytes, target, llamaReady, st.GGUFVenvReady)

	outDir, err := s.resolveOutDir(req.OutputDir)
	if err == nil {
		if freeBytes, diskErr := s.freeDiskFn(existingAncestor(outDir)); diskErr == nil {
			if spaceErr := CheckDiskSpace(freeBytes, plan.PeakDiskBytes); spaceErr != nil {
				plan.Warnings = append(plan.Warnings, spaceErr.Error())
			}
		}
	}
	return plan, nil
}

// StartExport 执行前置检查（依赖与 10% 安全缓冲磁盘预检），获取重任务互斥锁并在后台运行导出流水线。
// 当 req.CleanupTemp 为真时，无论成功、失败或取消，都会在 defer 中清理临时 FP16 目录与临时 F16 GGUF。
func (s *Service) StartExport(ctx context.Context, req ExportRequest) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	base, err := s.lookupModel(strings.TrimSpace(req.BaseModelID))
	if err != nil {
		return "", err
	}
	target, err := parseTargetFormat(req.Target)
	if err != nil {
		return "", err
	}

	var (
		hasAdapter   bool
		ad           adapterMeta
		checkpoint   string
		stagedDir    string
		cleanupStage = func() {}
	)
	if adapterID := strings.TrimSpace(req.AdapterID); adapterID != "" {
		ad, err = s.lookupAdapter(adapterID)
		if err != nil {
			return "", err
		}
		checkpoint = strings.TrimSpace(req.Checkpoint)
		if checkpoint == "" {
			checkpoint = ad.BestCheckpoint
		}
		stagedDir, cleanupStage, err = adapter.StageCheckpointDir(ad.AdapterPath, checkpoint)
		if err != nil {
			return "", err
		}
		hasAdapter = true
	}
	cleanupOnErr := true
	defer func() {
		if cleanupOnErr {
			cleanupStage()
		}
	}()

	st, err := s.detectEnv(ctx)
	if err != nil {
		return "", err
	}
	llamaReady := isLlamaReadyForTarget(st, target)
	backend := s.backendFromStatus(st)
	isTorch := backend == "torch"
	plan := BuildPlanForBackend(backend, base.ModelType, base.QuantBits, base.SizeBytes, target, llamaReady, st.GGUFVenvReady)

	outDir, err := s.resolveOutDir(req.OutputDir)
	if err != nil {
		return "", err
	}
	freeBytes, err := s.freeDiskFn(existingAncestor(outDir))
	if err != nil {
		return "", fmt.Errorf("检测输出目录磁盘空间失败: %w", err)
	}
	if err := CheckDiskSpace(freeBytes, plan.PeakDiskBytes); err != nil {
		return "", err
	}

	needsFuse := (plan.Route == RouteNativeF16) || hasAdapter || base.QuantBits > 0
	var (
		fusePython string
		ggufPython string
		fuseScript string
	)
	if needsFuse {
		if isTorch {
			fusePython, err = s.requireTorchPython()
		} else {
			fusePython, err = s.requireMLXPython()
		}
		if err != nil {
			return "", err
		}
	}
	if plan.Route == RouteLlamaCPP {
		if !isRegularFile(st.ConvertScriptPath) {
			msg := "未找到 llama.cpp 转换脚本（convert_hf_to_gguf.py）：请先运行 brew install llama.cpp 或在设置中指定本地 llama.cpp 目录。"
			if isTorch {
				msg = "未找到 llama.cpp 转换脚本（convert_hf_to_gguf.py）：请前往「环境设置」点击「补齐 GGUF 依赖」自动下载，或在设置中指定本地 llama.cpp 目录。"
			}
			return "", errorsx.New(
				errorsx.CodeMissingLlamaCPP,
				msg,
				"convert_hf_to_gguf.py not found: "+st.ConvertScriptPath,
			)
		}
		if target != TargetF16 && !isExecutableFile(st.LlamaQuantizePath) {
			msg := "未找到 llama-quantize 可执行文件：量化 GGUF 导出依赖 llama.cpp，请先运行 brew install llama.cpp 或在设置中指定本地目录。"
			if isTorch {
				msg = "未找到 llama-quantize.exe 可执行文件：量化 GGUF 导出依赖 Windows 版 llama.cpp，请下载官方 llama.cpp Windows 发行包并在「环境设置」中配置本地 llama.cpp 目录（custom_llama_cpp_dir）。"
			}
			return "", errorsx.New(
				errorsx.CodeMissingLlamaCPP,
				msg,
				"llama-quantize not found or not executable: "+st.LlamaQuantizePath,
			)
		}
		if isTorch {
			ggufPython, err = s.requireTorchGGUFPython(st.GGUFVenvReady)
		} else {
			ggufPython, err = s.requireGGUFPython(st.GGUFVenvReady)
		}
		if err != nil {
			return "", err
		}
	}
	if isTorch && needsFuse {
		fuseScript, err = s.ensureTorchFuseHelperScript()
		if err != nil {
			return "", err
		}
	}

	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return "", err
	}

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return "", fmt.Errorf("创建导出目录失败: %w", err)
	}

	jobID := newID()
	stem := buildOutputStem(req.OutputName, ad.Name, base, target)
	finalGGUFPath := filepath.Join(outDir, stem+".gguf")
	if _, statErr := os.Stat(finalGGUFPath); statErr == nil {
		finalGGUFPath = filepath.Join(outDir, stem+"-"+jobID[:8]+".gguf")
	}
	finalPartPath := finalGGUFPath + ".part"
	tempDir := filepath.Join(outDir, ".tmp-gguf-"+jobID)
	tempHFDir := filepath.Join(tempDir, "hf_fp16")
	tempF16GGUF := filepath.Join(tempDir, "model-f16.gguf")

	exportCtx, cancel := context.WithCancel(ctx)
	var taskID string
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindExportGGUF, "导出 GGUF "+stem, cancel)
		if err != nil {
			cancel()
			return "", err
		}
	} else {
		taskID = string(task.KindExportGGUF) + "-" + jobID
	}

	now := time.Now().Unix()
	if _, err := s.db.SQL().Exec(
		`INSERT INTO export_jobs (id, kind, source_model_id, adapter_id, checkpoint, target_format, output_path, status, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)`,
		jobID,
		string(task.KindExportGGUF),
		base.ID,
		nullIfEmpty(ad.ID),
		nullIfEmpty(checkpoint),
		string(target),
		finalGGUFPath,
		now,
	); err != nil {
		cancel()
		if s.tasks != nil {
			s.tasks.ReleaseHeavy(taskID)
		}
		return "", fmt.Errorf("写入 GGUF 导出任务记录失败: %w", err)
	}

	cleanupOnErr = false
	runFn := s.processRunner()

	go func() {
		committed := false
		defer func() {
			if !committed {
				_ = os.Remove(finalPartPath)
			}
			if req.CleanupTemp {
				_ = os.RemoveAll(tempDir)
			}
			cleanupStage()
			cancel()
			if s.tasks != nil {
				s.tasks.ReleaseHeavy(taskID)
			}
		}()

		tracker := &progressTracker{
			tasks:  s.tasks,
			taskID: taskID,
		}

		failOrStop := func(runErr error, captured []string, stageLabel string) {
			if isCanceledErr(exportCtx, runErr) {
				s.finalizeExportJob(jobID, "stopped", "导出任务已取消")
				s.logLine(taskID, "stderr", "GGUF 导出已取消。")
				return
			}
			raw := strings.Join(captured, "\n")
			if raw != "" {
				raw = raw + "\n" + runErr.Error()
			} else {
				raw = runErr.Error()
			}
			appErr := errorsx.Translate(raw)
			msg := fmt.Sprintf("%s失败：%s", stageLabel, appErr.UserMessage)
			s.finalizeExportJob(jobID, "failed", appErr.UserMessage)
			s.logLine(taskID, "stderr", msg)
		}

		if needsFuse || target != TargetF16 {
			if mkErr := os.MkdirAll(tempDir, 0o755); mkErr != nil {
				failOrStop(fmt.Errorf("创建临时导出目录失败: %w", mkErr), nil, "准备临时目录")
				return
			}
		}

		if plan.Route == RouteNativeF16 {
			if mkErr := os.MkdirAll(tempHFDir, 0o755); mkErr != nil {
				failOrStop(fmt.Errorf("创建临时 FP16 目录失败: %w", mkErr), nil, "准备临时目录")
				return
			}
			args := []string{
				"-m", "mlx_lm.fuse",
				"--model", base.LocalPath,
			}
			if hasAdapter {
				args = append(args, "--adapter-path", stagedDir)
			}
			if plan.NeedsDequantize {
				args = append(args, "--dequantize")
			}
			args = append(args,
				"--save-path", tempHFDir,
				"--export-gguf",
				"--gguf-path", defaultNativeGGUFName,
			)

			tracker.update(0.05, "正在通过 mlx_lm.fuse 原生导出 F16 GGUF...")
			s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", fusePython, strings.Join(args, " ")))
			captured, runErr := s.runStageCommand(exportCtx, runFn, task.ProcessSpec{
				Cmd:  fusePython,
				Args: args,
				Env:  hfEnv,
			}, taskID, tracker, 0.05, 0.95, "原生导出 F16 GGUF")
			if runErr != nil {
				failOrStop(runErr, captured, "原生导出 F16 GGUF")
				return
			}

			srcGGUF, findErr := locateNativeGGUF(tempHFDir, defaultNativeGGUFName)
			if findErr != nil {
				failOrStop(findErr, captured, "校验原生导出产物")
				return
			}
			tracker.update(0.95, "正在完成 GGUF 输出文件提交...")
			if err := exportCtx.Err(); err != nil {
				failOrStop(err, nil, "提交原生导出 GGUF")
				return
			}
			if err := commitGGUF(srcGGUF, finalPartPath, finalGGUFPath); err != nil {
				failOrStop(err, nil, "写入目标 GGUF 文件")
				return
			}
			committed = true
			s.finalizeExportJob(jobID, "completed", "")
			tracker.update(1.0, "GGUF 导出完成")
			s.logLine(taskID, "stdout", fmt.Sprintf("GGUF 文件已保存至 %s", finalGGUFPath))
			return
		}

		// llama_cpp 通用路径：可选 fuse [--dequantize] -> convert_hf_to_gguf.py --outtype f16 -> 可选 llama-quantize。
		convertInputDir := base.LocalPath
		if needsFuse {
			if mkErr := os.MkdirAll(tempHFDir, 0o755); mkErr != nil {
				failOrStop(fmt.Errorf("创建临时 FP16 目录失败: %w", mkErr), nil, "准备临时目录")
				return
			}
			var fuseArgs []string
			if isTorch {
				fuseArgs = []string{
					fuseScript,
					"--model", base.LocalPath,
				}
				if hasAdapter {
					fuseArgs = append(fuseArgs, "--adapter-path", stagedDir)
				}
				fuseArgs = append(fuseArgs, "--save-path", tempHFDir)
			} else {
				fuseArgs = []string{
					"-m", "mlx_lm.fuse",
					"--model", base.LocalPath,
				}
				if hasAdapter {
					fuseArgs = append(fuseArgs, "--adapter-path", stagedDir)
				}
				if plan.NeedsDequantize {
					fuseArgs = append(fuseArgs, "--dequantize")
				}
				fuseArgs = append(fuseArgs, "--save-path", tempHFDir)
			}

			tracker.update(0.05, "正在融合/准备 FP16 中间权重（0–35%）...")
			s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", fusePython, strings.Join(fuseArgs, " ")))
			captured, runErr := s.runStageCommand(exportCtx, runFn, task.ProcessSpec{
				Cmd:  fusePython,
				Args: fuseArgs,
				Env:  hfEnv,
			}, taskID, tracker, 0.05, 0.35, "融合/反量化权重")
			if runErr != nil {
				failOrStop(runErr, captured, "融合/反量化权重")
				return
			}
			convertInputDir = tempHFDir
		} else {
			tracker.update(0.35, "未挂载 Adapter 且基座为非量化模型，跳过融合步骤")
			s.logLine(taskID, "stdout", "未挂载 Adapter 且基座非量化，直接将基座目录传入 convert_hf_to_gguf.py")
		}
		tracker.update(0.35, "正在调用 convert_hf_to_gguf.py 转换为 F16 GGUF...")

		convertOutPath := finalPartPath
		if target != TargetF16 {
			convertOutPath = tempF16GGUF
		}
		convertArgs := []string{
			st.ConvertScriptPath,
			convertInputDir,
			"--outfile", convertOutPath,
			"--outtype", "f16",
		}
		s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", ggufPython, strings.Join(convertArgs, " ")))
		captured, runErr := s.runStageCommand(exportCtx, runFn, task.ProcessSpec{
			Cmd:  ggufPython,
			Args: convertArgs,
			Env:  hfEnv,
		}, taskID, tracker, 0.35, 0.70, "转换 HF 至 F16 GGUF")
		if runErr != nil {
			failOrStop(runErr, captured, "转换 HF 至 F16 GGUF")
			return
		}
		if err := ensureNonEmptyFile(convertOutPath); err != nil {
			failOrStop(fmt.Errorf("转换步骤未生成有效的 F16 GGUF 文件: %w", err), captured, "校验 F16 GGUF")
			return
		}
		tracker.update(0.70, "F16 GGUF 转换完成")

		if target != TargetF16 {
			level := target.QuantizeLevel()
			quantArgs := []string{tempF16GGUF, finalPartPath, level}
			tracker.update(0.72, fmt.Sprintf("正在调用 llama-quantize 量化为 %s...", level))
			s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", st.LlamaQuantizePath, strings.Join(quantArgs, " ")))
			captured, runErr := s.runStageCommand(exportCtx, runFn, task.ProcessSpec{
				Cmd:  st.LlamaQuantizePath,
				Args: quantArgs,
				Env:  hfEnv,
			}, taskID, tracker, 0.70, 0.95, "量化 GGUF")
			if runErr != nil {
				failOrStop(runErr, captured, "量化 GGUF")
				return
			}
			tracker.update(0.95, fmt.Sprintf("%s 量化完成，正在提交输出文件...", level))
		} else {
			tracker.update(0.95, "无需二次量化，正在提交输出文件...")
		}

		if err := ensureNonEmptyFile(finalPartPath); err != nil {
			failOrStop(fmt.Errorf("导出完成但产物文件无效: %w", err), nil, "校验最终 GGUF")
			return
		}
		if err := exportCtx.Err(); err != nil {
			failOrStop(err, nil, "提交最终 GGUF")
			return
		}
		if err := os.Rename(finalPartPath, finalGGUFPath); err != nil {
			failOrStop(fmt.Errorf("提交目标 GGUF 文件失败: %w", err), nil, "提交最终 GGUF")
			return
		}
		committed = true
		s.finalizeExportJob(jobID, "completed", "")
		tracker.update(1.0, "GGUF 导出完成")
		s.logLine(taskID, "stdout", fmt.Sprintf("GGUF 文件已保存至 %s", finalGGUFPath))
	}()

	return jobID, nil
}

// WriteModelfile 在 GGUF 文件同目录生成独立命名的 Modelfile 并返回其绝对路径。
func (s *Service) WriteModelfile(ggufPath, modelType, systemPrompt string) (string, error) {
	trimmed := strings.TrimSpace(ggufPath)
	if trimmed == "" {
		return "", errors.New("GGUF 文件路径不能为空")
	}
	absGGUF, err := filepath.Abs(trimmed)
	if err != nil {
		return "", fmt.Errorf("解析 GGUF 路径失败: %w", err)
	}
	absGGUF = filepath.Clean(absGGUF)
	if err := ensureNonEmptyFile(absGGUF); err != nil {
		return "", fmt.Errorf("GGUF 文件不存在或为空: %w", err)
	}

	stem := strings.TrimSuffix(filepath.Base(absGGUF), filepath.Ext(absGGUF))
	outPath := filepath.Join(filepath.Dir(absGGUF), stem+".Modelfile")
	content := BuildModelfile(absGGUF, modelType, systemPrompt)
	if err := os.WriteFile(outPath, []byte(content), 0o644); err != nil {
		return "", fmt.Errorf("写入 Modelfile 失败: %w", err)
	}
	return outPath, nil
}

// ImportToOllama 校验模型名称、Modelfile 文件与 Ollama CLI 可用性，并执行 `ollama create <modelName> -f <modelfilePath>`。
func (s *Service) ImportToOllama(ctx context.Context, modelName, modelfilePath string) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	trimmedName := strings.TrimSpace(modelName)
	if trimmedName == "" || !reOllamaModelName.MatchString(trimmedName) {
		return errorsx.New("invalid_ollama_name", "Ollama 模型名称不合法：仅允许字母、数字及 . _ : / -，且须以字母或数字开头。", trimmedName)
	}

	trimmedPath := strings.TrimSpace(modelfilePath)
	if trimmedPath == "" {
		return errors.New("Modelfile 路径不能为空")
	}
	absMF, err := filepath.Abs(trimmedPath)
	if err != nil {
		return fmt.Errorf("解析 Modelfile 路径失败: %w", err)
	}
	if err := ensureNonEmptyFile(absMF); err != nil {
		return fmt.Errorf("Modelfile 不存在或为空: %w", err)
	}

	lookFn := s.lookPathFn
	if lookFn == nil {
		lookFn = exec.LookPath
	}
	ollamaPath, err := lookFn("ollama")
	if err != nil || strings.TrimSpace(ollamaPath) == "" {
		return errorsx.New(
			"missing_ollama",
			"未找到 Ollama 命令：请先安装 Ollama 并确保 ollama 已加入系统 PATH 后重试。",
			fmt.Sprintf("lookPath ollama failed: %v", err),
		)
	}

	runFn := s.processRunner()
	var (
		mu       sync.Mutex
		captured []string
	)
	runErr := runFn(ctx, task.ProcessSpec{
		Cmd:  ollamaPath,
		Args: []string{"create", trimmedName, "-f", absMF},
	}, func(stream, line string) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return
		}
		mu.Lock()
		captured = appendTail(captured, trimmed, maxCapturedErrLines)
		mu.Unlock()
	})
	if isCanceledErr(ctx, runErr) {
		return ctx.Err()
	}
	if runErr != nil {
		raw := strings.Join(captured, "\n")
		if raw != "" {
			raw = raw + "\n" + runErr.Error()
		} else {
			raw = runErr.Error()
		}
		return errorsx.New("ollama_import_failed", "导入 Ollama 失败：请确认 Ollama 服务已启动且 Modelfile 语法正确。", raw)
	}
	return nil
}

// ListJobs 按创建时间倒序返回全部 GGUF 导出任务记录（kind='export_gguf'）。
func (s *Service) ListJobs() ([]ExportJobRecord, error) {
	rows, err := s.db.SQL().Query(
		`SELECT id, kind, COALESCE(source_model_id, ''), COALESCE(adapter_id, ''),
		        COALESCE(checkpoint, ''), COALESCE(target_format, ''),
		        COALESCE(output_path, ''), status, COALESCE(error_summary, ''), created_at
		 FROM export_jobs
		 WHERE kind = ?
		 ORDER BY created_at DESC, id DESC`,
		string(task.KindExportGGUF),
	)
	if err != nil {
		return nil, fmt.Errorf("查询 GGUF 导出任务列表失败: %w", err)
	}
	defer rows.Close()

	out := make([]ExportJobRecord, 0)
	for rows.Next() {
		var rec ExportJobRecord
		if err := rows.Scan(
			&rec.ID,
			&rec.Kind,
			&rec.SourceModelID,
			&rec.AdapterID,
			&rec.Checkpoint,
			&rec.TargetFormat,
			&rec.OutputPath,
			&rec.Status,
			&rec.ErrorSummary,
			&rec.CreatedAt,
		); err != nil {
			return nil, fmt.Errorf("解析 GGUF 导出任务记录失败: %w", err)
		}
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历 GGUF 导出任务列表失败: %w", err)
	}
	return out, nil
}

type progressTracker struct {
	mu     sync.Mutex
	tasks  *task.Manager
	taskID string
	last   float64
}

func (p *progressTracker) update(progress float64, msg string) {
	p.mu.Lock()
	if progress < p.last {
		progress = p.last
	}
	if progress > 1.0 {
		progress = 1.0
	}
	p.last = progress
	p.mu.Unlock()
	if p.tasks != nil {
		p.tasks.UpdateProgress(p.taskID, progress, msg)
	}
}

func (s *Service) runStageCommand(
	ctx context.Context,
	runFn func(context.Context, task.ProcessSpec, func(stream, line string)) error,
	spec task.ProcessSpec,
	taskID string,
	tracker *progressTracker,
	startProgress, endProgress float64,
	stageLabel string,
) ([]string, error) {
	var (
		mu       sync.Mutex
		captured []string
		jsonErr  string
	)
	err := runFn(ctx, spec, func(stream, line string) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return
		}
		if stream == "stdout" && strings.HasPrefix(trimmed, "{") {
			var ev fuseHelperEvent
			if json.Unmarshal([]byte(trimmed), &ev) == nil && ev.Event != "" {
				switch ev.Event {
				case "progress":
					if ev.Progress >= 0 && ev.Progress <= 1 {
						val := startProgress + (endProgress-startProgress)*ev.Progress
						msg := ev.Message
						if msg == "" {
							msg = stageLabel
						}
						tracker.update(val, msg)
					}
					if ev.Message != "" {
						s.logLine(taskID, stream, ev.Message)
					}
				case "error":
					mu.Lock()
					jsonErr = ev.Message
					captured = appendTail(captured, ev.Message, maxCapturedErrLines)
					mu.Unlock()
				}
				return
			}
		}
		mu.Lock()
		captured = appendTail(captured, trimmed, maxCapturedErrLines)
		mu.Unlock()
		s.logLine(taskID, stream, trimmed)
		if pct, ok := parseProgressPercent(trimmed); ok {
			val := startProgress + (endProgress-startProgress)*(pct/100.0)
			tracker.update(val, fmt.Sprintf("%s（%.0f%%）", stageLabel, pct))
		}
	})
	mu.Lock()
	tail := append([]string(nil), captured...)
	jErr := jsonErr
	mu.Unlock()
	if err == nil && jErr != "" {
		err = errors.New(jErr)
	}
	return tail, err
}

func parseProgressPercent(line string) (float64, bool) {
	m := reProgressPercent.FindStringSubmatch(line)
	if len(m) != 2 {
		return 0, false
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil || v < 0 || v > 100 {
		return 0, false
	}
	return v, true
}

func (s *Service) lookupModel(id string) (modelMeta, error) {
	if id == "" {
		return modelMeta{}, errors.New("底座模型 ID 不能为空")
	}
	var m modelMeta
	err := s.db.SQL().QueryRow(
		`SELECT id, local_path, COALESCE(repo_id, ''), COALESCE(model_type, ''), COALESCE(quant_bits, 0), size_bytes
		 FROM models WHERE id = ?`,
		id,
	).Scan(&m.ID, &m.LocalPath, &m.RepoID, &m.ModelType, &m.QuantBits, &m.SizeBytes)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return modelMeta{}, fmt.Errorf("未找到底座模型记录: %s", id)
		}
		return modelMeta{}, fmt.Errorf("查询底座模型失败: %w", err)
	}
	return m, nil
}

func (s *Service) lookupAdapter(id string) (adapterMeta, error) {
	var a adapterMeta
	err := s.db.SQL().QueryRow(
		`SELECT id, name, adapter_path, COALESCE(best_checkpoint, '')
		 FROM adapters WHERE id = ?`,
		id,
	).Scan(&a.ID, &a.Name, &a.AdapterPath, &a.BestCheckpoint)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return adapterMeta{}, fmt.Errorf("未找到 Adapter 记录: %s", id)
		}
		return adapterMeta{}, fmt.Errorf("查询 Adapter 记录失败: %w", err)
	}
	return a, nil
}

func (s *Service) detectEnv(ctx context.Context) (env.Status, error) {
	if s.detectEnvFn != nil {
		return s.detectEnvFn(ctx)
	}
	if s.envSvc != nil {
		return s.envSvc.Detect(ctx)
	}
	return env.Status{}, nil
}

func (s *Service) backendFromStatus(st env.Status) string {
	if s.backendFn != nil {
		return strings.ToLower(strings.TrimSpace(s.backendFn()))
	}
	if b := strings.ToLower(strings.TrimSpace(st.Backend)); b != "" {
		return b
	}
	if s.envSvc != nil {
		return strings.ToLower(strings.TrimSpace(s.envSvc.Backend()))
	}
	return "mlx"
}

func (s *Service) requireTorchPython() (string, error) {
	var pyPath string
	if s.runtimePythonFn != nil {
		pyPath = s.runtimePythonFn()
	} else if s.envSvc != nil {
		pyPath = s.envSvc.TorchPythonPath()
	} else {
		pyPath = env.VenvPythonPathForOS(runtime.GOOS, s.paths.TorchVenvDir)
	}
	if !isExecutableFile(pyPath) {
		return "", errorsx.New(
			"torch_env_missing",
			"PyTorch 运行环境（torch-venv）尚未就绪：请先前往「环境设置」完成运行时虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) requireTorchGGUFPython(ggufVenvReady bool) (string, error) {
	pyPath, err := s.requireTorchPython()
	if err != nil {
		return "", err
	}
	if !ggufVenvReady {
		return "", errorsx.New(
			"gguf_env_missing",
			"torch-venv 尚未补齐 GGUF 转换依赖：请先前往「环境设置」点击「补齐 GGUF 依赖」后重试。",
			fmt.Sprintf("ggufVenvReady=%v python=%s", ggufVenvReady, pyPath),
		)
	}
	return pyPath, nil
}

func (s *Service) ensureTorchFuseHelperScript() (string, error) {
	scriptPath := filepath.Join(s.paths.ScriptsDir, "torch_fuse_helper.py")
	if info, err := os.Stat(scriptPath); err == nil && info.Mode().IsRegular() {
		return scriptPath, nil
	}
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return "", fmt.Errorf("同步 torch_fuse_helper.py 失败: %w", err)
	}
	return scriptPath, nil
}

func (s *Service) requireMLXPython() (string, error) {
	var pyPath string
	if s.envSvc != nil {
		pyPath = s.envSvc.MLXPythonPath()
	} else {
		pyPath = filepath.Join(s.paths.MLXVenvDir, "bin", "python")
	}
	if !isExecutableFile(pyPath) {
		return "", errorsx.New(
			"mlx_env_missing",
			"MLX 运行环境尚未就绪：请先前往「环境设置」完成 MLX 虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) requireGGUFPython(ggufVenvReady bool) (string, error) {
	var pyPath string
	if s.envSvc != nil {
		pyPath = s.envSvc.GGUFPythonPath()
	} else {
		pyPath = filepath.Join(s.paths.GGUFVenvDir, "bin", "python")
	}
	if !ggufVenvReady || !isExecutableFile(pyPath) {
		return "", errorsx.New(
			"gguf_env_missing",
			"GGUF 转换环境（gguf-venv）尚未就绪：请先前往「环境设置」安装 GGUF 转换依赖后重试。",
			fmt.Sprintf("ggufVenvReady=%v python=%s", ggufVenvReady, pyPath),
		)
	}
	return pyPath, nil
}

func (s *Service) buildHFEnv() ([]string, error) {
	if s.envSvc != nil {
		return s.envSvc.HFEnv()
	}
	return os.Environ(), nil
}

func (s *Service) artifactsRoot() string {
	if s.settings == nil {
		return ""
	}
	cfg, err := s.settings.Load()
	if err != nil {
		return ""
	}
	return cfg.ArtifactsRoot
}

func (s *Service) resolveOutDir(raw string) (string, error) {
	if trimmed := strings.TrimSpace(raw); trimmed != "" {
		abs, err := filepath.Abs(trimmed)
		if err != nil {
			return "", fmt.Errorf("解析导出目录失败: %w", err)
		}
		return filepath.Clean(abs), nil
	}
	return filepath.Clean(s.paths.ExportsDir(s.artifactsRoot())), nil
}

func (s *Service) processRunner() func(context.Context, task.ProcessSpec, func(stream, line string)) error {
	if s.runProcessFn != nil {
		return s.runProcessFn
	}
	return task.RunProcess
}

func (s *Service) finalizeExportJob(jobID, status, errSummary string) {
	_, _ = s.db.SQL().Exec(
		`UPDATE export_jobs SET status = ?, error_summary = ? WHERE id = ?`,
		status,
		nullIfEmpty(errSummary),
		jobID,
	)
}

func (s *Service) logLine(taskID, stream, line string) {
	if s.tasks != nil {
		s.tasks.AppendLog(taskID, stream, line)
	}
}

func isLlamaReadyForTarget(st env.Status, target TargetFormat) bool {
	if strings.TrimSpace(st.ConvertScriptPath) == "" {
		return false
	}
	if target == TargetF16 {
		return true
	}
	return strings.TrimSpace(st.LlamaQuantizePath) != ""
}

func parseTargetFormat(raw TargetFormat) (TargetFormat, error) {
	t := NormalizeTargetFormat(raw)
	if !IsValidTargetFormat(t) {
		return "", errorsx.New(
			"invalid_target_format",
			fmt.Sprintf("不支持的 GGUF 目标格式 %q：仅支持 f16、q8_0、q5_k_m、q4_k_m、q4_0。", strings.TrimSpace(string(raw))),
			string(raw),
		)
	}
	return t, nil
}

func buildOutputStem(outputName, adapterName string, base modelMeta, target TargetFormat) string {
	name := strings.TrimSpace(outputName)
	name = strings.TrimSuffix(name, ".gguf")
	if name == "" {
		if strings.TrimSpace(adapterName) != "" {
			name = adapterName + "-" + string(target)
		} else if strings.TrimSpace(base.RepoID) != "" {
			parts := strings.Split(base.RepoID, "/")
			name = parts[len(parts)-1] + "-" + string(target)
		} else {
			name = filepath.Base(base.LocalPath) + "-" + string(target)
		}
	}
	cleaned := strings.Trim(reSafeName.ReplaceAllString(strings.ReplaceAll(name, "/", "-"), "-"), "-.")
	if cleaned == "" {
		return "model-" + string(target)
	}
	return cleaned
}

func locateNativeGGUF(dir, preferred string) (string, error) {
	candidate := filepath.Join(dir, preferred)
	if err := ensureNonEmptyFile(candidate); err == nil {
		return candidate, nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", fmt.Errorf("读取临时导出目录失败: %w", err)
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".gguf") {
			continue
		}
		p := filepath.Join(dir, entry.Name())
		if err := ensureNonEmptyFile(p); err == nil {
			return p, nil
		}
	}
	return "", errors.New("mlx_lm.fuse --export-gguf 未生成有效的 .gguf 文件")
}

func commitGGUF(srcPath, partPath, finalPath string) error {
	if err := os.Rename(srcPath, finalPath); err == nil {
		return nil
	}
	// 兜底：跨文件系统或异常重命名时，先复制到同目录 .part 文件再原子改名。
	src, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer src.Close()
	dst, err := os.OpenFile(partPath, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(dst, src); err != nil {
		_ = dst.Close()
		return err
	}
	if err := dst.Sync(); err != nil {
		_ = dst.Close()
		return err
	}
	if err := dst.Close(); err != nil {
		return err
	}
	return os.Rename(partPath, finalPath)
}

func defaultFreeDisk(path string) (int64, error) {
	snap, err := sysmon.Read(path)
	if err != nil {
		return 0, err
	}
	if snap.FreeDiskBytes > uint64(math.MaxInt64) {
		return math.MaxInt64, nil
	}
	return int64(snap.FreeDiskBytes), nil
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

func ensureNonEmptyFile(path string) error {
	fi, err := os.Stat(path)
	if err != nil {
		return err
	}
	if !fi.Mode().IsRegular() || fi.Size() <= 0 {
		return fmt.Errorf("file %q is not a non-empty regular file", path)
	}
	return nil
}

func isRegularFile(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	fi, err := os.Stat(path)
	return err == nil && fi.Mode().IsRegular()
}

func isExecutableFile(path string) bool {
	return env.IsExecutableFileForOS(runtime.GOOS, path)
}

func isCanceledErr(ctx context.Context, err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || (ctx != nil && ctx.Err() != nil)
}

func appendTail(lines []string, line string, max int) []string {
	lines = append(lines, line)
	if len(lines) > max {
		lines = lines[len(lines)-max:]
	}
	return lines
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
