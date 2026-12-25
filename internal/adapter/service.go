package adapter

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
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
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
	// StageBase 表示对比评测正在执行基座模型推理（第 1 阶段）。
	StageBase = "base"
	// StageAdapter 表示基座模型进程已退出释放后，正在执行基座 + LoRA Adapter 推理（第 2 阶段）。
	StageAdapter = "adapter"

	finalAdapterFilename    = "adapters.safetensors"
	peftSafetensorsFilename = "adapter_model.safetensors"
	peftBinFilename         = "adapter_model.bin"
	peftCheckpointsDirName  = "checkpoints"
	adapterConfigName       = "adapter_config.json"
	defaultMaxTokens        = 512
	maxCapturedErrLines     = 80
)

var (
	reStepCheckpoint     = regexp.MustCompile(`^(\d+)_adapters\.safetensors$`)
	rePEFTStepCheckpoint = regexp.MustCompile(`^step-(\d+)$`)
)

// CheckpointInfo 描述单个 LoRA 检查点权重文件信息。
type CheckpointInfo struct {
	Filename  string   `json:"filename"`
	FullPath  string   `json:"full_path"`
	Step      int      `json:"step"`
	SizeBytes int64    `json:"size_bytes"`
	IsFinal   bool     `json:"is_final"`
	ValLoss   *float64 `json:"val_loss,omitempty"`
	TrainLoss *float64 `json:"train_loss,omitempty"`
	Rank      int      `json:"rank,omitempty"`
}

// PruneResult 描述按验证损失保留 Top K 检查点后的清理统计。
type PruneResult struct {
	Deleted    []string `json:"deleted"`
	KeptCount  int      `json:"kept_count"`
	FreedBytes int64    `json:"freed_bytes"`
}

// AdapterRecord 描述一条 LoRA Adapter 记录及其检查点扫描结果。
type AdapterRecord struct {
	ID             string           `json:"id"`
	Name           string           `json:"name"`
	RunID          string           `json:"run_id"`
	BaseModelID    string           `json:"base_model_id"`
	BaseModelName  string           `json:"base_model_name"`
	AdapterPath    string           `json:"adapter_path"`
	BestCheckpoint string           `json:"best_checkpoint"`
	Format         string           `json:"format"`
	Notes          string           `json:"notes"`
	SizeBytes      int64            `json:"size_bytes"`
	Checkpoints    []CheckpointInfo `json:"checkpoints"`
	CreatedAt      int64            `json:"created_at"`
}

// CompareRequest 描述基座 vs LoRA 严格顺序对比评测请求参数。
type CompareRequest struct {
	BaseModelID  string  `json:"base_model_id"`
	AdapterID    string  `json:"adapter_id"`
	Checkpoint   string  `json:"checkpoint"`
	SystemPrompt string  `json:"system_prompt"`
	Prompt       string  `json:"prompt"`
	Temperature  float64 `json:"temperature"`
	MaxTokens    int     `json:"max_tokens"`
}

// CompareResult 描述基座与 LoRA Adapter 顺序对比评测结果。
type CompareResult struct {
	BaseText          string  `json:"base_text"`
	BaseReasoning     string  `json:"base_reasoning"`
	BaseDurationMs    int64   `json:"base_duration_ms"`
	BaseTokPerSec     float64 `json:"base_tok_per_sec"`
	AdapterText       string  `json:"adapter_text"`
	AdapterReasoning  string  `json:"adapter_reasoning"`
	AdapterDurationMs int64   `json:"adapter_duration_ms"`
	AdapterTokPerSec  float64 `json:"adapter_tok_per_sec"`
}

// FuseRequest 描述调用 mlx_lm.fuse 将 LoRA 融合为独立 MLX 模型的请求参数。
type FuseRequest struct {
	BaseModelID string `json:"base_model_id"`
	AdapterID   string `json:"adapter_id"`
	Checkpoint  string `json:"checkpoint"`
	OutputDir   string `json:"output_dir"`
	OutputName  string `json:"output_name"`
	Dequantize  bool   `json:"dequantize"`
}

type compareHelperEvent struct {
	Event      string  `json:"event"`
	Text       string  `json:"text"`
	Reasoning  string  `json:"reasoning"`
	DurationMs int64   `json:"duration_ms"`
	TokPerSec  float64 `json:"tok_per_sec"`
	Message    string  `json:"message"`
}

type fuseHelperEvent struct {
	Event    string  `json:"event"`
	Progress float64 `json:"progress"`
	Message  string  `json:"message"`
}

type checkpointRef struct {
	format      string // "mlx" | "peft"
	normName    string
	stepDirName string
	isFinal     bool
	isStepDir   bool
}

type rawModelConfig struct {
	ModelType          string `json:"model_type"`
	Quantization       *quantBlock
	QuantizationConfig *quantBlock
}

type quantBlock struct {
	Bits int `json:"bits"`
}

// Service 管理 LoRA Adapter 元数据、检查点、外部导入、严格顺序对比评测与 MLX 权重融合。
type Service struct {
	paths    config.Paths
	settings *config.Store
	db       *db.DB
	tasks    *task.Manager
	envSvc   *env.Service
	modelSvc *model.Service

	// 测试注入钩子，默认使用真实系统实现。
	runProcessFn    func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error
	backendFn       func() string
	detectEnvFn     func(ctx context.Context) (env.Status, error)
	runtimePythonFn func() string
}

// NewService 创建 LoRA Adapter 管理与融合服务实例。
func NewService(paths config.Paths, settings *config.Store, database *db.DB, tasks *task.Manager, envSvc *env.Service, modelSvc *model.Service) *Service {
	return &Service{
		paths:        paths,
		settings:     settings,
		db:           database,
		tasks:        tasks,
		envSvc:       envSvc,
		modelSvc:     modelSvc,
		runProcessFn: task.RunProcess,
	}
}

// StageCheckpointDir 为 MLX / PyTorch(PEFT) 工具准备 --adapter-path 目录。
// MLX：若目标为 adapters.safetensors 则直接返回原目录与空清理函数；若目标为非 final 检查点，
// 则创建仅含软链接的临时目录（保持 macOS 现有行为）。
// PEFT：若目标为 checkpoints/step-<N> 目录（或在同时存在 .safetensors 时显式选择 .bin），
// 则创建临时目录并直接复制 adapter_config.json 与权重文件（避免 Windows POSIX 软链权限问题）。
func StageCheckpointDir(adapterDir, checkpoint string) (stagedDir string, cleanup func(), err error) {
	noop := func() {}
	trimmedDir := strings.TrimSpace(adapterDir)
	if trimmedDir == "" {
		return "", noop, errors.New("Adapter 目录路径不能为空")
	}
	absDir, err := filepath.Abs(trimmedDir)
	if err != nil {
		return "", noop, fmt.Errorf("解析 Adapter 目录失败: %w", err)
	}
	absDir = filepath.Clean(absDir)

	dirInfo, err := os.Stat(absDir)
	if err != nil || !dirInfo.IsDir() {
		return "", noop, errors.New("Adapter 目录不存在或不可访问")
	}

	targetName := strings.TrimSpace(checkpoint)
	if targetName == "" {
		ckpts, _ := scanCheckpoints(absDir)
		targetName = pickBestCheckpoint(ckpts)
		if targetName == "" {
			return "", noop, errors.New("Adapter 目录中缺少有效的权重文件（adapters.safetensors、*_adapters.safetensors、adapter_model.safetensors 或 checkpoints/step-*）")
		}
	}

	ref, err := parseCheckpointRef(targetName)
	if err != nil {
		return "", noop, err
	}

	if ref.format == "peft" {
		if ref.isStepDir {
			ckptsRoot := filepath.Join(absDir, peftCheckpointsDirName)
			srcDir := filepath.Join(ckptsRoot, ref.stepDirName)
			if !isDirectChildOf(srcDir, ckptsRoot) {
				return "", noop, errorsx.New("invalid_path", "非法的检查点路径：目录不在 Adapter checkpoints 目录内。", targetName)
			}
			srcInfo, statErr := os.Stat(srcDir)
			if statErr != nil || !srcInfo.IsDir() {
				return "", noop, fmt.Errorf("PEFT 检查点目录不存在或不可访问: %s", ref.normName)
			}
			return stagePEFTDirByCopy(srcDir, "")
		}

		cfgPath := filepath.Join(absDir, adapterConfigName)
		if !isNonEmptyRegularFile(cfgPath) {
			return "", noop, errors.New("Adapter 目录缺少有效的 adapter_config.json 文件")
		}
		targetPath := filepath.Join(absDir, ref.normName)
		if !isDirectChildOf(targetPath, absDir) {
			return "", noop, errorsx.New("invalid_path", "非法的检查点路径：文件不在 Adapter 目录内。", targetName)
		}
		if !isNonEmptyRegularFile(targetPath) {
			return "", noop, fmt.Errorf("检查点文件不存在或为空（0 字节）: %s", ref.normName)
		}
		// 若显式要求 .bin 且根目录同时存在 .safetensors，则复制到独立目录避免 PeftModel 优先加载 .safetensors。
		if ref.normName == peftBinFilename && isNonEmptyRegularFile(filepath.Join(absDir, peftSafetensorsFilename)) {
			return stagePEFTDirByCopy(absDir, peftBinFilename)
		}
		return absDir, noop, nil
	}

	cfgPath := filepath.Join(absDir, adapterConfigName)
	cfgInfo, err := os.Stat(cfgPath)
	if err != nil || !cfgInfo.Mode().IsRegular() || cfgInfo.Size() <= 0 {
		return "", noop, errors.New("Adapter 目录缺少有效的 adapter_config.json 文件")
	}

	targetPath := filepath.Join(absDir, ref.normName)
	if !isDirectChildOf(targetPath, absDir) {
		return "", noop, errorsx.New("invalid_path", "非法的检查点路径：文件不在 Adapter 目录内。", targetName)
	}

	targetInfo, err := os.Stat(targetPath)
	if err != nil {
		return "", noop, fmt.Errorf("检查点文件不存在或不可访问: %s", ref.normName)
	}
	if !targetInfo.Mode().IsRegular() || targetInfo.Size() <= 0 {
		return "", noop, fmt.Errorf("检查点文件无效或为空（0 字节）: %s", ref.normName)
	}

	if ref.normName == finalAdapterFilename {
		return absDir, noop, nil
	}

	tmpDir, err := os.MkdirTemp("", "mlx-adapter-stage-*")
	if err != nil {
		return "", noop, fmt.Errorf("创建临时检查点目录失败: %w", err)
	}

	if err := os.Symlink(cfgPath, filepath.Join(tmpDir, adapterConfigName)); err != nil {
		_ = os.RemoveAll(tmpDir)
		return "", noop, fmt.Errorf("创建 adapter_config.json 软链接失败: %w", err)
	}
	if err := os.Symlink(targetPath, filepath.Join(tmpDir, finalAdapterFilename)); err != nil {
		_ = os.RemoveAll(tmpDir)
		return "", noop, fmt.Errorf("创建检查点权重软链接失败: %w", err)
	}

	var once sync.Once
	cleanFn := func() {
		once.Do(func() {
			_ = os.RemoveAll(tmpDir)
		})
	}
	return tmpDir, cleanFn, nil
}

// List 按创建时间倒序返回全部 LoRA Adapter 记录及扫描后的检查点清单。
func (s *Service) List() ([]AdapterRecord, error) {
	rows, err := s.db.SQL().Query(
		`SELECT a.id, a.name, COALESCE(a.run_id, ''), COALESCE(a.base_model_id, ''),
		        COALESCE(NULLIF(TRIM(m.repo_id), ''), m.local_path, ''),
		        a.adapter_path, COALESCE(a.best_checkpoint, ''), COALESCE(a.notes, ''), a.created_at
		 FROM adapters a
		 LEFT JOIN models m ON a.base_model_id = m.id
		 ORDER BY a.created_at DESC, a.id DESC`,
	)
	if err != nil {
		return nil, fmt.Errorf("查询 Adapter 列表失败: %w", err)
	}
	defer rows.Close()

	out := make([]AdapterRecord, 0)
	for rows.Next() {
		var rec AdapterRecord
		if err := rows.Scan(
			&rec.ID,
			&rec.Name,
			&rec.RunID,
			&rec.BaseModelID,
			&rec.BaseModelName,
			&rec.AdapterPath,
			&rec.BestCheckpoint,
			&rec.Notes,
			&rec.CreatedAt,
		); err != nil {
			return nil, fmt.Errorf("解析 Adapter 记录失败: %w", err)
		}
		ckpts, totalSize := scanCheckpoints(rec.AdapterPath)
		rec.Checkpoints = ckpts
		rec.SizeBytes = totalSize
		rec.Format = detectAdapterFormat(ckpts)
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历 Adapter 列表失败: %w", err)
	}
	// 先显式关闭主查询游标，再按 run_id 补充指标，避免 SQLite 单连接池嵌套查询阻塞。
	_ = rows.Close()
	for i := range out {
		s.enrichCheckpointsWithMetrics(out[i].RunID, out[i].Checkpoints)
	}
	return out, nil
}

// ImportExternal 校验外部 Adapter 目录（adapter_config.json + adapters.safetensors 或 *_adapters.safetensors）并登记入库。
func (s *Service) ImportExternal(name, baseModelID, dirPath, notes string) (AdapterRecord, error) {
	trimmedDir := strings.TrimSpace(dirPath)
	if trimmedDir == "" {
		return AdapterRecord{}, errors.New("Adapter 目录路径不能为空")
	}
	absDir, err := filepath.Abs(trimmedDir)
	if err != nil {
		return AdapterRecord{}, fmt.Errorf("解析 Adapter 目录路径失败: %w", err)
	}
	absDir = filepath.Clean(absDir)

	fi, err := os.Stat(absDir)
	if err != nil || !fi.IsDir() {
		return AdapterRecord{}, errors.New("Adapter 目录不存在或不可访问")
	}

	ckpts, _ := scanCheckpoints(absDir)
	bestCkpt := pickBestCheckpoint(ckpts)
	rootCfgPath := filepath.Join(absDir, adapterConfigName)
	if _, statErr := os.Stat(rootCfgPath); statErr == nil {
		if err := validateAdapterConfigFile(rootCfgPath); err != nil {
			return AdapterRecord{}, err
		}
	} else {
		// 兼容仅包含 checkpoints/step-<N>/ 子目录的 PEFT Adapter。
		ref, refErr := parseCheckpointRef(bestCkpt)
		if refErr != nil || ref.format != "peft" || !ref.isStepDir {
			return AdapterRecord{}, errors.New("外部 Adapter 目录缺少有效的 adapter_config.json 文件")
		}
		stepCfg := filepath.Join(absDir, peftCheckpointsDirName, ref.stepDirName, adapterConfigName)
		if err := validateAdapterConfigFile(stepCfg); err != nil {
			return AdapterRecord{}, err
		}
	}
	if bestCkpt == "" {
		return AdapterRecord{}, errors.New("外部 Adapter 目录缺少有效的权重文件（adapters.safetensors、*_adapters.safetensors、adapter_model.safetensors 或 checkpoints/step-*）")
	}

	trimmedBaseID := strings.TrimSpace(baseModelID)
	if trimmedBaseID != "" {
		if _, _, err := s.lookupModel(trimmedBaseID); err != nil {
			return AdapterRecord{}, err
		}
	}

	var existingID string
	dupErr := s.db.SQL().QueryRow(`SELECT id FROM adapters WHERE adapter_path = ?`, absDir).Scan(&existingID)
	if dupErr == nil {
		return AdapterRecord{}, errors.New("该 Adapter 目录已在列表中，请勿重复导入")
	}
	if !errors.Is(dupErr, sql.ErrNoRows) {
		return AdapterRecord{}, fmt.Errorf("检查 Adapter 是否重复失败: %w", dupErr)
	}

	displayName := strings.TrimSpace(name)
	if displayName == "" {
		displayName = filepath.Base(absDir)
	}

	id := newID()
	now := time.Now().Unix()
	if _, err := s.db.SQL().Exec(
		`INSERT INTO adapters (id, name, run_id, base_model_id, adapter_path, best_checkpoint, notes, created_at)
		 VALUES (?, ?, NULL, ?, ?, ?, ?, ?)`,
		id,
		displayName,
		nullIfEmpty(trimmedBaseID),
		absDir,
		bestCkpt,
		strings.TrimSpace(notes),
		now,
	); err != nil {
		return AdapterRecord{}, fmt.Errorf("写入 Adapter 记录失败: %w", err)
	}

	return s.getAdapter(id)
}

// UpdateMeta 更新指定 Adapter 的显示名称与备注。
func (s *Service) UpdateMeta(id, name, notes string) error {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return errors.New("Adapter ID 不能为空")
	}
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		return errors.New("Adapter 名称不能为空")
	}

	res, err := s.db.SQL().Exec(
		`UPDATE adapters SET name = ?, notes = ? WHERE id = ?`,
		trimmedName,
		strings.TrimSpace(notes),
		trimmedID,
	)
	if err != nil {
		return fmt.Errorf("更新 Adapter 元数据失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err == nil && affected == 0 {
		return fmt.Errorf("未找到 Adapter 记录: %s", trimmedID)
	}
	return nil
}

// DeleteCheckpoint 安全删除指定 Adapter 目录中的单个检查点文件或 PEFT step 目录，并在需要时更新 best_checkpoint。
func (s *Service) DeleteCheckpoint(id, filename string) error {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return errors.New("Adapter ID 不能为空")
	}
	trimmedFile := strings.TrimSpace(filename)
	ref, err := parseCheckpointRef(trimmedFile)
	if err != nil {
		return err
	}

	rec, err := s.getAdapter(trimmedID)
	if err != nil {
		return err
	}

	cleanDir := filepath.Clean(rec.AdapterPath)
	if ref.format == "peft" && ref.isStepDir {
		ckptsRoot := filepath.Join(cleanDir, peftCheckpointsDirName)
		target := filepath.Join(ckptsRoot, ref.stepDirName)
		if !isDirectChildOf(target, ckptsRoot) {
			return errorsx.New("invalid_path", "拒绝删除 Adapter checkpoints 目录之外的文件。", trimmedFile)
		}
		rootInfo, err := os.Lstat(ckptsRoot)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("检查点目录不存在: %s", ref.normName)
			}
			return fmt.Errorf("读取 checkpoints 目录信息失败: %w", err)
		}
		if rootInfo.Mode()&os.ModeSymlink != 0 || !rootInfo.IsDir() {
			return errorsx.New("invalid_path", "拒绝操作：checkpoints 目录不能是软链接且必须为真实目录。", trimmedFile)
		}
		linfo, err := os.Lstat(target)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("检查点目录不存在: %s", ref.normName)
			}
			return fmt.Errorf("读取检查点目录信息失败: %w", err)
		}
		if linfo.Mode()&os.ModeSymlink != 0 || !linfo.IsDir() {
			return errorsx.New("invalid_path", "目标路径不是合法的检查点目录。", trimmedFile)
		}
		if err := os.RemoveAll(target); err != nil {
			return fmt.Errorf("删除检查点目录失败: %w", err)
		}
	} else {
		target := filepath.Join(cleanDir, ref.normName)
		if !isDirectChildOf(target, cleanDir) {
			return errorsx.New("invalid_path", "拒绝删除 Adapter 目录之外的文件。", trimmedFile)
		}

		linfo, err := os.Lstat(target)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("检查点文件不存在: %s", ref.normName)
			}
			return fmt.Errorf("读取检查点文件信息失败: %w", err)
		}
		if linfo.IsDir() {
			return errorsx.New("invalid_path", "目标路径是目录而非检查点文件。", trimmedFile)
		}

		if err := os.Remove(target); err != nil {
			return fmt.Errorf("删除检查点文件失败: %w", err)
		}
	}

	if rec.BestCheckpoint == trimmedFile || rec.BestCheckpoint == ref.normName {
		ckpts, _ := scanCheckpoints(cleanDir)
		s.enrichCheckpointsWithMetrics(rec.RunID, ckpts)
		newBest := pickBestCheckpointByRankOrLatest(ckpts)
		if _, err := s.db.SQL().Exec(
			`UPDATE adapters SET best_checkpoint = ? WHERE id = ?`,
			nullIfEmpty(newBest),
			trimmedID,
		); err != nil {
			return fmt.Errorf("更新 best_checkpoint 失败: %w", err)
		}
	}
	return nil
}

// PruneCheckpointsKeepTop 按验证损失仅保留排名前 keepTop 的检查点，
// 始终保留未评估检查点（如外部导入或缺少验证损失的步数），并默认保留最终权重。
func (s *Service) PruneCheckpointsKeepTop(id string, keepTop int, keepFinal bool) (PruneResult, error) {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return PruneResult{}, errors.New("Adapter ID 不能为空")
	}
	if keepTop <= 0 {
		keepTop = 3
	}

	rec, err := s.getAdapter(trimmedID)
	if err != nil {
		return PruneResult{}, err
	}

	res := PruneResult{
		Deleted: make([]string, 0),
	}
	rankedCount := 0
	for _, c := range rec.Checkpoints {
		if !c.IsFinal && c.ValLoss != nil && c.Rank > 0 {
			rankedCount++
		}
	}
	// 没有任何可比较的验证损失时，不做任何删除（即使 keepFinal=false 也避免误删最终权重）。
	if rankedCount == 0 {
		res.KeptCount = len(rec.Checkpoints)
		return res, nil
	}

	var toDelete []CheckpointInfo
	for _, c := range rec.Checkpoints {
		if c.IsFinal {
			if keepFinal {
				res.KeptCount++
			} else {
				toDelete = append(toDelete, c)
			}
			continue
		}
		if c.ValLoss != nil && c.Rank > keepTop {
			toDelete = append(toDelete, c)
			continue
		}
		res.KeptCount++
	}

	for _, c := range toDelete {
		if err := s.DeleteCheckpoint(trimmedID, c.Filename); err != nil {
			return res, err
		}
		res.Deleted = append(res.Deleted, c.Filename)
		res.FreedBytes += c.SizeBytes
	}
	return res, nil
}

// DeleteAdapter 删除 Adapter 记录，可选同时删除磁盘上的 Adapter 目录。
func (s *Service) DeleteAdapter(id string, deleteFiles bool) error {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return errors.New("Adapter ID 不能为空")
	}

	rec, err := s.getAdapter(trimmedID)
	if err != nil {
		return err
	}

	if deleteFiles && strings.TrimSpace(rec.AdapterPath) != "" {
		cleanPath := filepath.Clean(rec.AdapterPath)
		if s.isProtectedPath(cleanPath) {
			return errorsx.New("invalid_path", "拒绝删除系统或应用关键目录。", cleanPath)
		}
		if err := os.RemoveAll(cleanPath); err != nil {
			return fmt.Errorf("删除 Adapter 文件失败: %w", err)
		}
	}

	if _, err := s.db.SQL().Exec(`DELETE FROM adapters WHERE id = ?`, trimmedID); err != nil {
		return fmt.Errorf("删除 Adapter 记录失败: %w", err)
	}
	return nil
}

// CompareBaseVsLoRA 获取重任务锁（KindCompareEval）并严格顺序执行基座与 LoRA 对比测试：
// 先启动基座模型进程并等待其彻底退出释放统一内存，再启动基座 + Adapter 进程。
func (s *Service) CompareBaseVsLoRA(ctx context.Context, req CompareRequest, onStage func(string)) (CompareResult, error) {
	if err := ctx.Err(); err != nil {
		return CompareResult{}, err
	}

	prompt := strings.TrimSpace(req.Prompt)
	if prompt == "" {
		return CompareResult{}, errors.New("对比测试提示词不能为空")
	}
	adapterID := strings.TrimSpace(req.AdapterID)
	if adapterID == "" {
		return CompareResult{}, errors.New("Adapter ID 不能为空")
	}

	rec, err := s.getAdapter(adapterID)
	if err != nil {
		return CompareResult{}, err
	}

	baseModelID := strings.TrimSpace(req.BaseModelID)
	if baseModelID == "" {
		baseModelID = rec.BaseModelID
	}
	if baseModelID == "" {
		return CompareResult{}, errors.New("未指定对比测试使用的底座模型")
	}

	baseModelPath, _, err := s.lookupModel(baseModelID)
	if err != nil {
		return CompareResult{}, err
	}

	checkpoint := strings.TrimSpace(req.Checkpoint)
	if checkpoint == "" {
		checkpoint = rec.BestCheckpoint
	}
	stagedDir, cleanupStage, err := StageCheckpointDir(rec.AdapterPath, checkpoint)
	if err != nil {
		return CompareResult{}, err
	}
	defer cleanupStage()

	backend := s.backend()
	pythonPath, err := s.requireRuntimePython(backend)
	if err != nil {
		return CompareResult{}, err
	}
	var backendFlags []string
	if backend == "torch" {
		envStatus, err := s.detectEnv(ctx)
		if err != nil {
			return CompareResult{}, err
		}
		backendFlags = append(backendFlags, "--backend=torch")
		if prov := strings.TrimSpace(envStatus.Provider); prov != "" {
			backendFlags = append(backendFlags, "--provider="+prov)
		}
		if envStatus.SelectedGPU != nil && envStatus.SelectedGPU.Index >= 0 {
			backendFlags = append(backendFlags, "--gpu-index="+strconv.Itoa(envStatus.SelectedGPU.Index))
		}
	}
	helperScript, err := s.ensureCompareHelperScript()
	if err != nil {
		return CompareResult{}, err
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return CompareResult{}, err
	}

	temp := req.Temperature
	if temp < 0 {
		temp = 0
	}
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxTokens
	}

	cmpCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var taskID string
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindCompareEval, "对比评测 "+rec.Name, cancel)
		if err != nil {
			return CompareResult{}, err
		}
		defer s.tasks.ReleaseHeavy(taskID)
	} else {
		taskID = "compare_eval-" + newID()
	}

	runFn := s.processRunner()

	// 阶段 1：仅运行基座模型，并等待其进程完全退出释放 unified memory。
	s.updateProgress(taskID, 0.1, "正在加载并运行基座模型（1/2）...")
	if onStage != nil {
		onStage(StageBase)
	}
	baseArgs := []string{
		helperScript,
		"--model=" + baseModelPath,
		"--system=" + req.SystemPrompt,
		"--prompt=" + prompt,
		"--temp=" + strconv.FormatFloat(temp, 'f', -1, 64),
		"--max-tokens=" + strconv.Itoa(maxTokens),
	}
	baseArgs = append(baseArgs, backendFlags...)
	baseEv, err := s.runCompareOnce(cmpCtx, taskID, pythonPath, baseArgs, hfEnv, runFn)
	if err != nil {
		s.updateProgress(taskID, 0, "对比评测失败（基座阶段）")
		return CompareResult{}, err
	}

	// 阶段 2：确认基座进程已结束，再加载基座 + Adapter。
	s.updateProgress(taskID, 0.5, "基座推理已完成并释放内存，正在运行基座 + LoRA Adapter（2/2）...")
	if onStage != nil {
		onStage(StageAdapter)
	}
	adapterArgs := []string{
		helperScript,
		"--model=" + baseModelPath,
		"--adapter=" + stagedDir,
		"--system=" + req.SystemPrompt,
		"--prompt=" + prompt,
		"--temp=" + strconv.FormatFloat(temp, 'f', -1, 64),
		"--max-tokens=" + strconv.Itoa(maxTokens),
	}
	adapterArgs = append(adapterArgs, backendFlags...)
	adapterEv, err := s.runCompareOnce(cmpCtx, taskID, pythonPath, adapterArgs, hfEnv, runFn)
	if err != nil {
		s.updateProgress(taskID, 0, "对比评测失败（Adapter 阶段）")
		return CompareResult{}, err
	}

	s.updateProgress(taskID, 1.0, "对比评测完成")
	return CompareResult{
		BaseText:          baseEv.Text,
		BaseReasoning:     baseEv.Reasoning,
		BaseDurationMs:    baseEv.DurationMs,
		BaseTokPerSec:     baseEv.TokPerSec,
		AdapterText:       adapterEv.Text,
		AdapterReasoning:  adapterEv.Reasoning,
		AdapterDurationMs: adapterEv.DurationMs,
		AdapterTokPerSec:  adapterEv.TokPerSec,
	}, nil
}

// StartFuse 获取重任务锁（KindFuse），调用 mlx_lm.fuse 合并权重为独立 MLX 模型，
// 记录 export_jobs（kind="fuse"），完成后登记入 models 表（source="fused"）。
func (s *Service) StartFuse(ctx context.Context, req FuseRequest) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	adapterID := strings.TrimSpace(req.AdapterID)
	if adapterID == "" {
		return "", errors.New("Adapter ID 不能为空")
	}
	rec, err := s.getAdapter(adapterID)
	if err != nil {
		return "", err
	}

	baseModelID := strings.TrimSpace(req.BaseModelID)
	if baseModelID == "" {
		baseModelID = rec.BaseModelID
	}
	if baseModelID == "" {
		return "", errors.New("未指定融合使用的底座模型")
	}
	baseModelPath, _, err := s.lookupModel(baseModelID)
	if err != nil {
		return "", err
	}

	checkpoint := strings.TrimSpace(req.Checkpoint)
	if checkpoint == "" {
		checkpoint = rec.BestCheckpoint
	}

	stagedDir, cleanupStage, err := StageCheckpointDir(rec.AdapterPath, checkpoint)
	if err != nil {
		return "", err
	}
	cleanupOnErr := true
	defer func() {
		if cleanupOnErr {
			cleanupStage()
		}
	}()

	backend := s.backend()
	isTorch := backend == "torch"
	pythonPath, err := s.requireRuntimePython(backend)
	if err != nil {
		return "", err
	}
	var fuseScript string
	if isTorch {
		fuseScript, err = s.ensureTorchFuseHelperScript()
		if err != nil {
			return "", err
		}
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return "", err
	}

	jobID := newID()
	outputName := strings.TrimSpace(req.OutputName)
	if outputName == "" {
		outputName = rec.Name + "-fused"
	}

	var absOut string
	if strings.TrimSpace(req.OutputDir) != "" {
		absOut, err = filepath.Abs(strings.TrimSpace(req.OutputDir))
		if err != nil {
			return "", fmt.Errorf("解析融合输出目录失败: %w", err)
		}
		absOut = filepath.Clean(absOut)
		if err := s.validateFuseOutputDir(absOut, baseModelPath, rec.AdapterPath); err != nil {
			return "", err
		}
	} else {
		exportsDir := s.paths.ExportsDir(s.artifactsRoot())
		if err := os.MkdirAll(exportsDir, 0o755); err != nil {
			return "", fmt.Errorf("创建导出目录失败: %w", err)
		}
		dirName := sanitizeDirName(outputName)
		candidate := filepath.Join(exportsDir, dirName)
		if _, statErr := os.Stat(candidate); statErr == nil {
			candidate = filepath.Join(exportsDir, dirName+"-"+jobID[:8])
		}
		absOut = candidate
	}

	fuseCtx, cancel := context.WithCancel(ctx)
	var taskID string
	if s.tasks != nil {
		taskID, err = s.tasks.AcquireHeavy(task.KindFuse, "融合模型 "+outputName, cancel)
		if err != nil {
			cancel()
			return "", err
		}
	} else {
		taskID = "fuse-" + jobID
	}

	targetFormat := "mlx"
	if isTorch {
		targetFormat = "hf"
	}
	now := time.Now().Unix()
	if _, err := s.db.SQL().Exec(
		`INSERT INTO export_jobs (id, kind, source_model_id, adapter_id, checkpoint, target_format, output_path, status, created_at)
		 VALUES (?, 'fuse', ?, ?, ?, ?, ?, 'running', ?)`,
		jobID,
		baseModelID,
		adapterID,
		nullIfEmpty(checkpoint),
		targetFormat,
		absOut,
		now,
	); err != nil {
		cancel()
		if s.tasks != nil {
			s.tasks.ReleaseHeavy(taskID)
		}
		return "", fmt.Errorf("写入融合任务记录失败: %w", err)
	}

	cleanupOnErr = false
	runFn := s.processRunner()

	var (
		args      []string
		startHint string
	)
	if isTorch {
		args = []string{
			fuseScript,
			"--model", baseModelPath,
			"--adapter-path", stagedDir,
			"--save-path", absOut,
		}
		startHint = "正在启动 torch_fuse_helper.py 合并权重..."
	} else {
		args = []string{
			"-m", "mlx_lm.fuse",
			"--model", baseModelPath,
			"--adapter-path", stagedDir,
			"--save-path", absOut,
		}
		if req.Dequantize {
			args = append(args, "--dequantize")
		}
		startHint = "正在启动 mlx_lm.fuse 合并权重..."
	}

	go func() {
		defer func() {
			cleanupStage()
			cancel()
			if s.tasks != nil {
				s.tasks.ReleaseHeavy(taskID)
			}
		}()

		s.updateProgress(taskID, 0.05, startHint)
		s.logLine(taskID, "stdout", fmt.Sprintf("执行: %s %s", pythonPath, strings.Join(args, " ")))

		var (
			mu       sync.Mutex
			captured []string
			jsonErr  string
		)
		spec := task.ProcessSpec{
			Cmd:  pythonPath,
			Args: args,
			Env:  hfEnv,
		}
		runErr := runFn(fuseCtx, spec, func(stream, line string) {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" {
				return
			}
			if isTorch && stream == "stdout" {
				var ev fuseHelperEvent
				if json.Unmarshal([]byte(trimmed), &ev) == nil && ev.Event != "" {
					switch ev.Event {
					case "progress":
						if ev.Progress >= 0 && ev.Progress <= 1 {
							s.updateProgress(taskID, ev.Progress, ev.Message)
						}
						if ev.Message != "" {
							s.logLine(taskID, "stdout", ev.Message)
						}
					case "error":
						mu.Lock()
						jsonErr = ev.Message
						mu.Unlock()
					case "done":
						s.logLine(taskID, "stdout", "PyTorch 权重融合完成。")
					}
					return
				}
			}
			mu.Lock()
			captured = appendTail(captured, trimmed, maxCapturedErrLines)
			mu.Unlock()
			s.logLine(taskID, stream, trimmed)
		})

		if errors.Is(runErr, context.Canceled) || fuseCtx.Err() != nil {
			s.finalizeExportJob(jobID, "stopped", "融合任务已取消")
			s.logLine(taskID, "stderr", "模型融合已取消。")
			s.updateProgress(taskID, 0, "模型融合已取消")
			return
		}
		mu.Lock()
		raw := strings.Join(captured, "\n")
		jErr := jsonErr
		mu.Unlock()
		if runErr != nil || jErr != "" {
			if jErr != "" {
				raw = jErr
			} else if runErr != nil {
				if raw != "" {
					raw = raw + "\n" + runErr.Error()
				} else {
					raw = runErr.Error()
				}
			}
			appErr := errorsx.Translate(raw)
			s.finalizeExportJob(jobID, "failed", appErr.UserMessage)
			s.logLine(taskID, "stderr", appErr.UserMessage)
			s.updateProgress(taskID, 0, "模型融合失败："+appErr.UserMessage)
			return
		}

		modelType, quantBits, sizeBytes, inspErr := inspectFusedModelDir(absOut)
		if inspErr != nil {
			msg := fmt.Sprintf("融合完成但产物校验失败: %v", inspErr)
			s.finalizeExportJob(jobID, "failed", msg)
			s.logLine(taskID, "stderr", msg)
			s.updateProgress(taskID, 0, "融合产物校验失败")
			return
		}

		if err := s.registerFusedModel(outputName, absOut, modelType, quantBits, sizeBytes); err != nil {
			msg := fmt.Sprintf("融合完成但登记模型库失败: %v", err)
			s.finalizeExportJob(jobID, "failed", msg)
			s.logLine(taskID, "stderr", msg)
			s.updateProgress(taskID, 0, "融合完成，登记失败")
			return
		}

		s.finalizeExportJob(jobID, "completed", "")
		s.updateProgress(taskID, 1.0, "模型融合完成并已加入模型库")
		s.logLine(taskID, "stdout", fmt.Sprintf("融合模型「%s」已保存至 %s 并登记到模型库。", outputName, absOut))
	}()

	return jobID, nil
}

func (s *Service) runCompareOnce(
	ctx context.Context,
	taskID string,
	pythonPath string,
	args []string,
	envList []string,
	runFn func(context.Context, task.ProcessSpec, func(stream, line string)) error,
) (compareHelperEvent, error) {
	spec := task.ProcessSpec{
		Cmd:  pythonPath,
		Args: args,
		Env:  envList,
	}

	var (
		mu       sync.Mutex
		gotRes   bool
		resEv    compareHelperEvent
		jsonErr  string
		captured []string
	)
	runErr := runFn(ctx, spec, func(stream, line string) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return
		}
		if stream == "stdout" {
			var ev compareHelperEvent
			if json.Unmarshal([]byte(trimmed), &ev) == nil && ev.Event != "" {
				mu.Lock()
				switch ev.Event {
				case "result":
					resEv = ev
					gotRes = true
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
		s.logLine(taskID, stream, trimmed)
	})

	if errors.Is(runErr, context.Canceled) || errors.Is(runErr, context.DeadlineExceeded) {
		return compareHelperEvent{}, runErr
	}
	if ctx.Err() != nil {
		return compareHelperEvent{}, ctx.Err()
	}
	if jsonErr != "" {
		return compareHelperEvent{}, errorsx.Translate(jsonErr)
	}
	if runErr != nil {
		raw := strings.Join(captured, "\n")
		if raw != "" {
			raw = raw + "\n" + runErr.Error()
		} else {
			raw = runErr.Error()
		}
		return compareHelperEvent{}, errorsx.Translate(raw)
	}
	if !gotRes {
		return compareHelperEvent{}, errorsx.Translate("compare_helper 未返回有效结果：" + strings.Join(captured, "\n"))
	}
	return resEv, nil
}

func (s *Service) getAdapter(id string) (AdapterRecord, error) {
	var rec AdapterRecord
	err := s.db.SQL().QueryRow(
		`SELECT a.id, a.name, COALESCE(a.run_id, ''), COALESCE(a.base_model_id, ''),
		        COALESCE(NULLIF(TRIM(m.repo_id), ''), m.local_path, ''),
		        a.adapter_path, COALESCE(a.best_checkpoint, ''), COALESCE(a.notes, ''), a.created_at
		 FROM adapters a
		 LEFT JOIN models m ON a.base_model_id = m.id
		 WHERE a.id = ?`,
		id,
	).Scan(
		&rec.ID,
		&rec.Name,
		&rec.RunID,
		&rec.BaseModelID,
		&rec.BaseModelName,
		&rec.AdapterPath,
		&rec.BestCheckpoint,
		&rec.Notes,
		&rec.CreatedAt,
	)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return AdapterRecord{}, fmt.Errorf("未找到 Adapter 记录: %s", id)
		}
		return AdapterRecord{}, fmt.Errorf("查询 Adapter 记录失败: %w", err)
	}
	ckpts, totalSize := scanCheckpoints(rec.AdapterPath)
	s.enrichCheckpointsWithMetrics(rec.RunID, ckpts)
	rec.Checkpoints = ckpts
	rec.SizeBytes = totalSize
	rec.Format = detectAdapterFormat(ckpts)
	return rec, nil
}

func (s *Service) lookupModel(modelID string) (localPath, label string, err error) {
	var repoID sql.NullString
	err = s.db.SQL().QueryRow(
		`SELECT local_path, repo_id FROM models WHERE id = ?`,
		modelID,
	).Scan(&localPath, &repoID)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return "", "", fmt.Errorf("未找到底座模型记录: %s", modelID)
		}
		return "", "", fmt.Errorf("查询底座模型失败: %w", err)
	}
	label = strings.TrimSpace(repoID.String)
	if label == "" {
		label = localPath
	}
	return localPath, label, nil
}

func (s *Service) registerFusedModel(repoID, absOut, modelType string, quantBits int, sizeBytes int64) error {
	now := time.Now().Unix()
	var quantArg any
	if quantBits > 0 {
		quantArg = quantBits
	}
	_, err := s.db.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)
		 ON CONFLICT(local_path) DO UPDATE SET
		   repo_id = excluded.repo_id,
		   model_type = excluded.model_type,
		   quant_bits = excluded.quant_bits,
		   size_bytes = excluded.size_bytes,
		   source = excluded.source`,
		newID(),
		repoID,
		absOut,
		nullIfEmpty(modelType),
		quantArg,
		sizeBytes,
		model.SourceFused,
		now,
	)
	return err
}

func (s *Service) finalizeExportJob(jobID, status, errSummary string) {
	_, _ = s.db.SQL().Exec(
		`UPDATE export_jobs SET status = ?, error_summary = ? WHERE id = ?`,
		status,
		nullIfEmpty(errSummary),
		jobID,
	)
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
	return env.Status{}, nil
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
		pyPath = s.envSvc.TorchPythonPath()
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
	if !env.IsExecutableFileForOS(runtime.GOOS, pyPath) {
		return "", errorsx.New(
			"mlx_env_missing",
			"MLX 运行环境尚未就绪：请先前往「环境设置」完成 MLX 虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) ensureCompareHelperScript() (string, error) {
	scriptPath := filepath.Join(s.paths.ScriptsDir, "compare_helper.py")
	if info, err := os.Stat(scriptPath); err == nil && info.Mode().IsRegular() {
		return scriptPath, nil
	}
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return "", fmt.Errorf("同步 compare_helper.py 失败: %w", err)
	}
	return scriptPath, nil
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

func (s *Service) isProtectedPath(cleanPath string) bool {
	root := s.artifactsRoot()
	return s.paths.IsProtectedPath(
		cleanPath,
		root,
		s.paths.RunsDir(root),
		s.paths.AdaptersDir(root),
		s.paths.ExportsDir(root),
	)
}

func (s *Service) validateFuseOutputDir(absOut, baseModelPath, adapterPath string) error {
	if s.isProtectedPath(absOut) {
		return errorsx.New("invalid_path", "拒绝将融合模型写入系统或应用关键目录，请重新选择空目录。", absOut)
	}
	if base := strings.TrimSpace(baseModelPath); base != "" {
		absBase := filepath.Clean(base)
		if config.IsSameOrAncestor(absOut, absBase) || config.IsSameOrAncestor(absBase, absOut) {
			return errorsx.New("invalid_path", "融合输出目录不能与底座模型目录重合或互相包含。", absOut)
		}
	}
	if ad := strings.TrimSpace(adapterPath); ad != "" {
		absAd := filepath.Clean(ad)
		if config.IsSameOrAncestor(absOut, absAd) || config.IsSameOrAncestor(absAd, absOut) {
			return errorsx.New("invalid_path", "融合输出目录不能与 Adapter 目录重合或互相包含。", absOut)
		}
	}
	info, err := os.Stat(absOut)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("检查融合输出目录失败: %w", err)
	}
	if !info.IsDir() {
		return errorsx.New("invalid_path", "融合输出路径已存在且不是目录，请选择其他路径。", absOut)
	}
	entries, err := os.ReadDir(absOut)
	if err != nil {
		return fmt.Errorf("读取融合输出目录失败: %w", err)
	}
	if len(entries) > 0 {
		return errorsx.New("invalid_path", "融合输出目录非空，请选择空目录或新建目录以避免覆盖已有文件。", absOut)
	}
	return nil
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

func validateAdapterConfigFile(path string) error {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 {
		return errors.New("外部 Adapter 目录缺少有效的 adapter_config.json 文件")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("读取 adapter_config.json 失败: %w", err)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil || obj == nil {
		return errors.New("外部 Adapter 目录的 adapter_config.json 不是有效的 JSON 对象")
	}
	return nil
}

func parseCheckpointName(name string) (step int, isFinal bool, ok bool) {
	if name == finalAdapterFilename {
		return 0, true, true
	}
	if m := reStepCheckpoint.FindStringSubmatch(name); len(m) == 2 {
		if parsed, err := strconv.Atoi(m[1]); err == nil {
			return parsed, false, true
		}
	}
	return 0, false, false
}

func parseCheckpointRef(raw string) (checkpointRef, error) {
	name := strings.TrimSpace(raw)
	if name == "" {
		return checkpointRef{}, errors.New("检查点标识不能为空")
	}
	if strings.ContainsRune(name, '\x00') || filepath.IsAbs(name) || strings.HasPrefix(name, "/") || strings.HasPrefix(name, `\`) {
		return checkpointRef{}, errorsx.New("invalid_path", "非法的检查点路径：禁止使用绝对路径或空字符。", raw)
	}

	norm := strings.TrimSuffix(strings.ReplaceAll(name, `\`, "/"), "/")
	if norm == "" || norm == "." || norm == ".." {
		return checkpointRef{}, errorsx.New("invalid_path", "非法的检查点路径：禁止使用目录跳转。", raw)
	}
	for _, seg := range strings.Split(norm, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return checkpointRef{}, errorsx.New("invalid_path", "非法的检查点路径：禁止包含路径跳转或空段。", raw)
		}
	}

	if !strings.Contains(norm, "/") {
		if step, isFinal, ok := parseCheckpointName(norm); ok {
			_ = step
			return checkpointRef{format: "mlx", normName: norm, isFinal: isFinal}, nil
		}
		if norm == peftSafetensorsFilename || norm == peftBinFilename {
			return checkpointRef{format: "peft", normName: norm, isFinal: true}, nil
		}
		return checkpointRef{}, errorsx.New("invalid_path", "不支持的检查点文件名：仅允许 MLX（adapters.safetensors、*_adapters.safetensors）或 PEFT（adapter_model.*、checkpoints/step-*）。", raw)
	}

	parts := strings.Split(norm, "/")
	if len(parts) == 2 && parts[0] == peftCheckpointsDirName && rePEFTStepCheckpoint.MatchString(parts[1]) {
		return checkpointRef{
			format:      "peft",
			normName:    path.Join(peftCheckpointsDirName, parts[1]),
			stepDirName: parts[1],
			isStepDir:   true,
		}, nil
	}
	return checkpointRef{}, errorsx.New("invalid_path", "不支持的检查点路径：仅允许 MLX 权重文件或 PEFT 的 checkpoints/step-<N> 目录。", raw)
}

func scanCheckpoints(adapterDir string) ([]CheckpointInfo, int64) {
	ckpts := make([]CheckpointInfo, 0)
	entries, err := os.ReadDir(adapterDir)
	if err != nil {
		return ckpts, 0
	}

	var totalSize int64
	cleanDir := filepath.Clean(adapterDir)
	for _, entry := range entries {
		fullPath := filepath.Join(cleanDir, entry.Name())
		info, err := os.Stat(fullPath)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		totalSize += info.Size()

		if step, isFinal, ok := parseCheckpointName(entry.Name()); ok {
			ckpts = append(ckpts, CheckpointInfo{
				Filename:  entry.Name(),
				FullPath:  fullPath,
				Step:      step,
				SizeBytes: info.Size(),
				IsFinal:   isFinal,
			})
			continue
		}
		if entry.Name() == peftSafetensorsFilename || entry.Name() == peftBinFilename {
			ckpts = append(ckpts, CheckpointInfo{
				Filename:  entry.Name(),
				FullPath:  fullPath,
				Step:      0,
				SizeBytes: info.Size(),
				IsFinal:   true,
			})
		}
	}

	// 兼容 PyTorch/PEFT 步数检查点目录：checkpoints/step-<N>/
	ckptsRoot := filepath.Join(cleanDir, peftCheckpointsDirName)
	if subEntries, err := os.ReadDir(ckptsRoot); err == nil {
		for _, entry := range subEntries {
			m := rePEFTStepCheckpoint.FindStringSubmatch(entry.Name())
			if len(m) != 2 {
				continue
			}
			step, convErr := strconv.Atoi(m[1])
			if convErr != nil {
				continue
			}
			ckptDir := filepath.Join(ckptsRoot, entry.Name())
			ckptSize, ok := peftCheckpointDirSize(ckptDir)
			if !ok {
				continue
			}
			totalSize += ckptSize
			ckpts = append(ckpts, CheckpointInfo{
				Filename:  path.Join(peftCheckpointsDirName, entry.Name()),
				FullPath:  ckptDir,
				Step:      step,
				SizeBytes: ckptSize,
				IsFinal:   false,
			})
		}
	}

	sort.Slice(ckpts, func(i, j int) bool {
		if ckpts[i].IsFinal != ckpts[j].IsFinal {
			return !ckpts[i].IsFinal
		}
		if ckpts[i].Step != ckpts[j].Step {
			return ckpts[i].Step < ckpts[j].Step
		}
		return ckpts[i].Filename < ckpts[j].Filename
	})
	return ckpts, totalSize
}

func peftCheckpointDirSize(dir string) (int64, bool) {
	info, err := os.Stat(dir)
	if err != nil || !info.IsDir() {
		return 0, false
	}
	if !isNonEmptyRegularFile(filepath.Join(dir, adapterConfigName)) {
		return 0, false
	}
	hasWeights := isNonEmptyRegularFile(filepath.Join(dir, peftSafetensorsFilename)) ||
		isNonEmptyRegularFile(filepath.Join(dir, peftBinFilename))
	if !hasWeights {
		return 0, false
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, false
	}
	var size int64
	for _, entry := range entries {
		fi, statErr := os.Stat(filepath.Join(dir, entry.Name()))
		if statErr != nil || !fi.Mode().IsRegular() {
			continue
		}
		size += fi.Size()
	}
	return size, true
}

func detectAdapterFormat(ckpts []CheckpointInfo) string {
	hasPEFT := false
	for _, c := range ckpts {
		ref, err := parseCheckpointRef(c.Filename)
		if err != nil {
			continue
		}
		if ref.format == "mlx" {
			return "mlx"
		}
		if ref.format == "peft" {
			hasPEFT = true
		}
	}
	if hasPEFT {
		return "peft"
	}
	return ""
}

func pickBestCheckpoint(ckpts []CheckpointInfo) string {
	var (
		hasMLXFinal  bool
		hasPEFTSafe  bool
		hasPEFTBin   bool
		bestStep     = -1
		bestStepName = ""
	)
	for _, c := range ckpts {
		if c.SizeBytes <= 0 {
			continue
		}
		if c.IsFinal {
			switch c.Filename {
			case finalAdapterFilename:
				hasMLXFinal = true
			case peftSafetensorsFilename:
				hasPEFTSafe = true
			case peftBinFilename:
				hasPEFTBin = true
			}
			continue
		}
		if c.Step > bestStep {
			bestStep = c.Step
			bestStepName = c.Filename
		}
	}
	switch {
	case hasMLXFinal:
		return finalAdapterFilename
	case hasPEFTSafe:
		return peftSafetensorsFilename
	case hasPEFTBin:
		return peftBinFilename
	default:
		return bestStepName
	}
}

func pickBestCheckpointByRankOrLatest(ckpts []CheckpointInfo) string {
	for _, c := range ckpts {
		if !c.IsFinal && c.SizeBytes > 0 && c.Rank == 1 {
			return c.Filename
		}
	}
	return pickBestCheckpoint(ckpts)
}

func (s *Service) enrichCheckpointsWithMetrics(runID string, ckpts []CheckpointInfo) {
	trimmedRunID := strings.TrimSpace(runID)
	if trimmedRunID == "" || len(ckpts) == 0 || s.db == nil {
		return
	}
	rows, err := s.db.SQL().Query(
		`SELECT step, split, loss
		 FROM training_metrics
		 WHERE run_id = ?
		 ORDER BY step ASC, id ASC`,
		trimmedRunID,
	)
	if err != nil {
		return
	}
	defer rows.Close()

	valByStep := make(map[int]float64)
	trainByStep := make(map[int]float64)
	for rows.Next() {
		var (
			step  int
			split string
			loss  float64
		)
		if err := rows.Scan(&step, &split, &loss); err != nil {
			return
		}
		if step <= 0 || math.IsNaN(loss) || math.IsInf(loss, 0) {
			continue
		}
		switch split {
		case "val":
			valByStep[step] = loss
		case "train":
			trainByStep[step] = loss
		}
	}
	if err := rows.Err(); err != nil {
		return
	}

	rankedIdx := make([]int, 0, len(ckpts))
	for i := range ckpts {
		if ckpts[i].IsFinal || ckpts[i].Step <= 0 {
			continue
		}
		if v, ok := valByStep[ckpts[i].Step]; ok {
			valCopy := v
			ckpts[i].ValLoss = &valCopy
			rankedIdx = append(rankedIdx, i)
		}
		if tr, ok := trainByStep[ckpts[i].Step]; ok {
			trainCopy := tr
			ckpts[i].TrainLoss = &trainCopy
		}
	}

	const tieTol = 1e-9
	sort.Slice(rankedIdx, func(a, b int) bool {
		ca := ckpts[rankedIdx[a]]
		cb := ckpts[rankedIdx[b]]
		diff := *ca.ValLoss - *cb.ValLoss
		if math.Abs(diff) > tieTol {
			return diff < 0
		}
		if ca.Step != cb.Step {
			return ca.Step < cb.Step
		}
		return ca.Filename < cb.Filename
	})
	for r, idx := range rankedIdx {
		ckpts[idx].Rank = r + 1
	}
}

func stagePEFTDirByCopy(srcDir, onlyWeightFile string) (string, func(), error) {
	cfgSrc := filepath.Join(srcDir, adapterConfigName)
	if !isNonEmptyRegularFile(cfgSrc) {
		return "", func() {}, errors.New("PEFT 检查点目录缺少有效的 adapter_config.json 文件")
	}
	weightFiles := make([]string, 0, 2)
	if onlyWeightFile != "" {
		if !isNonEmptyRegularFile(filepath.Join(srcDir, onlyWeightFile)) {
			return "", func() {}, fmt.Errorf("PEFT 检查点缺少权重文件: %s", onlyWeightFile)
		}
		weightFiles = append(weightFiles, onlyWeightFile)
	} else {
		for _, wf := range []string{peftSafetensorsFilename, peftBinFilename} {
			if isNonEmptyRegularFile(filepath.Join(srcDir, wf)) {
				weightFiles = append(weightFiles, wf)
			}
		}
		if len(weightFiles) == 0 {
			return "", func() {}, errors.New("PEFT 检查点目录缺少有效的权重文件（adapter_model.safetensors 或 adapter_model.bin）")
		}
	}

	tmpDir, err := os.MkdirTemp("", "peft-adapter-stage-*")
	if err != nil {
		return "", func() {}, fmt.Errorf("创建临时 PEFT 检查点目录失败: %w", err)
	}
	if err := copyRegularFile(cfgSrc, filepath.Join(tmpDir, adapterConfigName)); err != nil {
		_ = os.RemoveAll(tmpDir)
		return "", func() {}, fmt.Errorf("复制 adapter_config.json 失败: %w", err)
	}
	for _, wf := range weightFiles {
		if err := copyRegularFile(filepath.Join(srcDir, wf), filepath.Join(tmpDir, wf)); err != nil {
			_ = os.RemoveAll(tmpDir)
			return "", func() {}, fmt.Errorf("复制检查点权重 %s 失败: %w", wf, err)
		}
	}
	var once sync.Once
	cleanFn := func() {
		once.Do(func() {
			_ = os.RemoveAll(tmpDir)
		})
	}
	return tmpDir, cleanFn, nil
}

func copyRegularFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}

func isNonEmptyRegularFile(p string) bool {
	info, err := os.Stat(p)
	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

func inspectFusedModelDir(dirPath string) (modelType string, quantBits int, totalSize int64, err error) {
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return "", 0, 0, fmt.Errorf("无法读取融合输出目录: %w", err)
	}
	var (
		hasConfig      bool
		configPath     string
		hasSafetensors bool
	)
	for _, entry := range entries {
		fullPath := filepath.Join(dirPath, entry.Name())
		info, statErr := os.Stat(fullPath)
		if statErr != nil || !info.Mode().IsRegular() {
			continue
		}
		totalSize += info.Size()
		lower := strings.ToLower(entry.Name())
		if lower == "config.json" && info.Size() > 0 {
			hasConfig = true
			configPath = fullPath
		}
		if strings.HasSuffix(lower, ".safetensors") && info.Size() > 0 {
			hasSafetensors = true
		}
	}
	if !hasConfig || configPath == "" {
		return "", 0, totalSize, errors.New("缺少有效的 config.json 文件")
	}
	if !hasSafetensors {
		return "", 0, totalSize, errors.New("缺少非空的 *.safetensors 权重文件")
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		return "", 0, totalSize, fmt.Errorf("读取 config.json 失败: %w", err)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil || obj == nil {
		return "", 0, totalSize, errors.New("config.json 不是有效的 JSON 对象")
	}
	var parsed rawModelConfig
	if raw, ok := obj["model_type"]; ok {
		_ = json.Unmarshal(raw, &parsed.ModelType)
	}
	if raw, ok := obj["quantization"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil {
			parsed.Quantization = &q
		}
	}
	if raw, ok := obj["quantization_config"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil {
			parsed.QuantizationConfig = &q
		}
	}
	if parsed.Quantization != nil && parsed.Quantization.Bits > 0 {
		quantBits = parsed.Quantization.Bits
	} else if parsed.QuantizationConfig != nil && parsed.QuantizationConfig.Bits > 0 {
		quantBits = parsed.QuantizationConfig.Bits
	}
	return strings.TrimSpace(parsed.ModelType), quantBits, totalSize, nil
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

func sanitizeDirName(name string) string {
	cleaned := strings.TrimSpace(name)
	replacer := strings.NewReplacer("/", "-", "\\", "-", " ", "-", "..", "-", ":", "-")
	cleaned = replacer.Replace(cleaned)
	cleaned = strings.Trim(cleaned, "-.")
	if cleaned == "" {
		return "fused-model"
	}
	return cleaned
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

func newID() string {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
