package dataset

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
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
	"mlx-workbench/python"
)

const (
	datasetStatusReady            = "ready"
	datasetStatusNeedsMoreSamples = "needs_more_samples"
	defaultMaxSeq                 = 2048
	defaultPreviewRows            = 5
	maxPreviewRows                = 50
)

// DatasetRecord 描述持久化到 SQLite 的训练数据集版本记录。
type DatasetRecord struct {
	ID              string `json:"id"`
	Name            string `json:"name"`
	ParentDatasetID string `json:"parent_dataset_id"`
	DirPath         string `json:"dir_path"`
	FormatType      string `json:"format_type"`
	TrainCount      int    `json:"train_count"`
	ValidCount      int    `json:"valid_count"`
	TestCount       int    `json:"test_count"`
	PendingCount    int    `json:"pending_count"`
	TokenStatsJSON  string `json:"token_stats_json"`
	Status          string `json:"status"`
	CreatedAt       int64  `json:"created_at"`
}

// TokenStats 描述 tokenizer_helper.py stats 返回的 token 长度分布统计。
type TokenStats struct {
	Count                int     `json:"count"`
	Min                  int     `json:"min"`
	P50                  int     `json:"p50"`
	P95                  int     `json:"p95"`
	Max                  int     `json:"max"`
	Mean                 float64 `json:"mean"`
	MaxSeq               int     `json:"max_seq"`
	OverLimitCount       int     `json:"over_limit_count"`
	OverLimitRatio       float64 `json:"over_limit_ratio"`
	UsedFallbackTemplate bool    `json:"used_fallback_template"`
}

// TemplatePreview 描述单条样本经 tokenizer.apply_chat_template 渲染后的预览结果。
type TemplatePreview struct {
	Index        int    `json:"index"`
	Line         int    `json:"line"`
	FormatType   string `json:"format_type"`
	Rendered     string `json:"rendered"`
	TokenCount   int    `json:"token_count"`
	UsedFallback bool   `json:"used_fallback"`
	Warning      string `json:"warning,omitempty"`
}

// Service 管理训练数据校验、切分导入、清洗导出、回流版本化及 token 统计/预览。
type Service struct {
	paths    config.Paths
	settings *config.Store
	db       *db.DB
	envSvc   *env.Service

	mu sync.Mutex // 串行化 pending 追加与版本合并，防止文件与计数竞态

	// 测试注入钩子，默认使用 runtime.GOOS 与 s.envSvc。
	goos            string
	backendFn       func() string
	runtimePythonFn func() string
}

// NewService 创建训练数据管理服务实例。
func NewService(paths config.Paths, settings *config.Store, database *db.DB, envSvc *env.Service) *Service {
	return &Service{
		paths:    paths,
		settings: settings,
		db:       database,
		envSvc:   envSvc,
	}
}

// ValidateFile 校验本地 JSONL 文件并返回结构化校验报告。
func (s *Service) ValidateFile(path string) (ValidationReport, error) {
	return ValidateFile(path)
}

// ImportSingleFile 校验并按比例切分单个 JSONL 文件，写入新的不可变数据集目录。
func (s *Service) ImportSingleFile(name, srcPath string, trainPct, validPct, testPct int, seed int64, skipInvalid bool) (DatasetRecord, error) {
	trimmedSrc := strings.TrimSpace(srcPath)
	if trimmedSrc == "" {
		return DatasetRecord{}, errors.New("源 JSONL 文件路径不能为空")
	}
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		trimmedName = strings.TrimSuffix(filepath.Base(trimmedSrc), filepath.Ext(trimmedSrc))
	}
	if trimmedName == "" {
		return DatasetRecord{}, errors.New("数据集名称不能为空")
	}
	if err := validateSplitPct(trainPct, validPct, testPct); err != nil {
		return DatasetRecord{}, err
	}

	report, err := ValidateFile(trimmedSrc)
	if err != nil {
		return DatasetRecord{}, err
	}
	if len(report.Errors) > 0 && !skipInvalid {
		first := report.Errors[0]
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("JSONL 校验未通过：共 %d 行错误（首个错误位于第 %d 行：%s），请修复或开启“跳过错误行”。", len(report.Errors), first.Line, first.Reason),
			formatLineErrors(report.Errors),
		)
	}
	if report.ValidLines == 0 {
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			"未检测到任何有效训练样本，无法导入数据集。",
			formatLineErrors(report.Errors),
		)
	}

	id := newID()
	destDir, err := s.createDatasetDir(id)
	if err != nil {
		return DatasetRecord{}, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(destDir)
		}
	}()

	trainCount, validCount, testCount, err := writeSplitFiles(
		trimmedSrc,
		destDir,
		report.FormatType,
		report.ValidLines,
		trainPct,
		validPct,
		testPct,
		seed,
	)
	if err != nil {
		return DatasetRecord{}, err
	}

	rec := DatasetRecord{
		ID:           id,
		Name:         trimmedName,
		DirPath:      destDir,
		FormatType:   storedFormatType(report.FormatType),
		TrainCount:   trainCount,
		ValidCount:   validCount,
		TestCount:    testCount,
		PendingCount: 0,
		Status:       datasetStatusReady,
		CreatedAt:    time.Now().Unix(),
	}
	if err := s.insertDataset(rec); err != nil {
		return DatasetRecord{}, err
	}
	cleanup = false
	return rec, nil
}

// ImportDirectory 校验包含 train.jsonl 与 valid.jsonl（可选 test.jsonl）的目录，
// 并复制到受管理的不可变数据集目录中。
func (s *Service) ImportDirectory(name, dirPath string) (DatasetRecord, error) {
	trimmedDir := strings.TrimSpace(dirPath)
	if trimmedDir == "" {
		return DatasetRecord{}, errors.New("数据集目录路径不能为空")
	}
	info, err := os.Stat(trimmedDir)
	if err != nil {
		return DatasetRecord{}, fmt.Errorf("访问数据集目录失败: %w", err)
	}
	if !info.IsDir() {
		return DatasetRecord{}, errors.New("指定路径不是目录")
	}

	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		trimmedName = filepath.Base(trimmedDir)
	}

	trainSrc := filepath.Join(trimmedDir, "train.jsonl")
	validSrc := filepath.Join(trimmedDir, "valid.jsonl")
	testSrc := filepath.Join(trimmedDir, "test.jsonl")

	if err := requireRegularFile(trainSrc, "train.jsonl"); err != nil {
		return DatasetRecord{}, err
	}
	if err := requireRegularFile(validSrc, "valid.jsonl"); err != nil {
		return DatasetRecord{}, err
	}

	hasTest := false
	if testInfo, err := os.Stat(testSrc); err == nil {
		if !testInfo.Mode().IsRegular() {
			return DatasetRecord{}, errors.New("目录中的 test.jsonl 不是常规文件")
		}
		hasTest = true
	} else if !errors.Is(err, os.ErrNotExist) {
		return DatasetRecord{}, fmt.Errorf("检查 test.jsonl 失败: %w", err)
	}

	trainRep, err := ValidateFile(trainSrc)
	if err != nil {
		return DatasetRecord{}, err
	}
	if len(trainRep.Errors) > 0 {
		first := trainRep.Errors[0]
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("train.jsonl 校验未通过：第 %d 行：%s", first.Line, first.Reason),
			formatLineErrors(trainRep.Errors),
		)
	}
	if trainRep.ValidLines == 0 {
		return DatasetRecord{}, errorsx.New(errorsx.CodeJSONLFormat, "train.jsonl 不包含任何有效样本。", "")
	}

	validRep, err := ValidateFile(validSrc)
	if err != nil {
		return DatasetRecord{}, err
	}
	if len(validRep.Errors) > 0 {
		first := validRep.Errors[0]
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("valid.jsonl 校验未通过：第 %d 行：%s", first.Line, first.Reason),
			formatLineErrors(validRep.Errors),
		)
	}
	if validRep.ValidLines == 0 {
		return DatasetRecord{}, errorsx.New(errorsx.CodeJSONLFormat, "valid.jsonl 不能为空，至少需要 1 条验证样本。", "")
	}
	if validRep.FormatType != "" && validRep.FormatType != trainRep.FormatType {
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("格式混用：train.jsonl 为 %s，valid.jsonl 为 %s。", trainRep.FormatType, validRep.FormatType),
			"",
		)
	}

	var testRep ValidationReport
	if hasTest {
		testRep, err = ValidateFile(testSrc)
		if err != nil {
			return DatasetRecord{}, err
		}
		if len(testRep.Errors) > 0 {
			first := testRep.Errors[0]
			return DatasetRecord{}, errorsx.New(
				errorsx.CodeJSONLFormat,
				fmt.Sprintf("test.jsonl 校验未通过：第 %d 行：%s", first.Line, first.Reason),
				formatLineErrors(testRep.Errors),
			)
		}
		if testRep.FormatType != "" && testRep.FormatType != trainRep.FormatType {
			return DatasetRecord{}, errorsx.New(
				errorsx.CodeJSONLFormat,
				fmt.Sprintf("格式混用：train.jsonl 为 %s，test.jsonl 为 %s。", trainRep.FormatType, testRep.FormatType),
				"",
			)
		}
	}

	id := newID()
	destDir, err := s.createDatasetDir(id)
	if err != nil {
		return DatasetRecord{}, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(destDir)
		}
	}()

	trainCount, err := copyCleanJSONL(trainSrc, filepath.Join(destDir, "train.jsonl"), trainRep.FormatType)
	if err != nil {
		return DatasetRecord{}, err
	}
	validCount, err := copyCleanJSONL(validSrc, filepath.Join(destDir, "valid.jsonl"), trainRep.FormatType)
	if err != nil {
		return DatasetRecord{}, err
	}
	testCount := 0
	if hasTest {
		testCount, err = copyCleanJSONL(testSrc, filepath.Join(destDir, "test.jsonl"), trainRep.FormatType)
		if err != nil {
			return DatasetRecord{}, err
		}
	}

	rec := DatasetRecord{
		ID:           id,
		Name:         trimmedName,
		DirPath:      destDir,
		FormatType:   storedFormatType(trainRep.FormatType),
		TrainCount:   trainCount,
		ValidCount:   validCount,
		TestCount:    testCount,
		PendingCount: 0,
		Status:       datasetStatusReady,
		CreatedAt:    time.Now().Unix(),
	}
	if err := s.insertDataset(rec); err != nil {
		return DatasetRecord{}, err
	}
	cleanup = false
	return rec, nil
}

// ExportCleanCopy 清洗 srcPath 中的坏行、空行、BOM 与 CRLF，将有效行原子写入 destPath。
func (s *Service) ExportCleanCopy(srcPath, destPath string) (kept, dropped int, err error) {
	report, err := ValidateFile(srcPath)
	if err != nil {
		return 0, 0, err
	}
	dropped = len(report.Errors)

	destDir := filepath.Dir(destPath)
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return 0, 0, fmt.Errorf("创建目标目录失败: %w", err)
	}

	tmp, err := os.CreateTemp(destDir, "."+filepath.Base(destPath)+".*.tmp")
	if err != nil {
		return 0, 0, fmt.Errorf("创建临时文件失败: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	bw := bufio.NewWriterSize(tmp, scannerInitBuf)
	scanErr := scanJSONLLines(srcPath, func(_ int, line string) error {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return nil
		}
		if _, reason := validateJSONLLine(trimmed, report.FormatType); reason != "" {
			return nil
		}
		if _, err := bw.WriteString(trimmed); err != nil {
			return err
		}
		if err := bw.WriteByte('\n'); err != nil {
			return err
		}
		kept++
		return nil
	})
	if scanErr != nil {
		_ = tmp.Close()
		return 0, 0, scanErr
	}
	if err := bw.Flush(); err != nil {
		_ = tmp.Close()
		return 0, 0, fmt.Errorf("刷新清洗副本失败: %w", err)
	}
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return 0, 0, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return 0, 0, fmt.Errorf("同步清洗副本失败: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return 0, 0, fmt.Errorf("关闭清洗副本失败: %w", err)
	}
	if err := os.Rename(tmpPath, destPath); err != nil {
		return 0, 0, fmt.Errorf("写入清洗副本失败: %w", err)
	}
	cleanup = false
	return kept, dropped, nil
}

// AppendPendingMessage 将单组对话追加到数据集目录的 pending.jsonl 并原子递增 pending_count。
// 仅允许 format_type == "messages"，绝不修改原有 train.jsonl / valid.jsonl / test.jsonl。
func (s *Service) AppendPendingMessage(datasetID string, messages []ChatTurn) error {
	if err := ValidateChatTurns(messages); err != nil {
		return errorsx.New(errorsx.CodeJSONLFormat, err.Error(), err.Error())
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	rec, err := s.getByID(datasetID)
	if err != nil {
		return err
	}
	if rec.FormatType != FormatMessages {
		return errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("仅支持向 messages 格式的数据集追加回流对话，当前数据集格式为 %s。", rec.FormatType),
			"dataset format mismatch: "+rec.FormatType,
		)
	}

	payload, err := json.Marshal(struct {
		Messages []ChatTurn `json:"messages"`
	}{Messages: messages})
	if err != nil {
		return fmt.Errorf("序列化回流对话失败: %w", err)
	}
	payload = append(payload, '\n')

	pendingPath := filepath.Join(rec.DirPath, "pending.jsonl")
	f, err := os.OpenFile(pendingPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("打开 pending.jsonl 失败: %w", err)
	}
	prevInfo, statErr := f.Stat()
	var prevSize int64
	if statErr == nil {
		prevSize = prevInfo.Size()
	}

	if _, err := f.Write(payload); err != nil {
		_ = f.Close()
		return fmt.Errorf("写入 pending.jsonl 失败: %w", err)
	}
	if err := f.Sync(); err != nil {
		if statErr == nil {
			_ = f.Truncate(prevSize)
		}
		_ = f.Close()
		return fmt.Errorf("同步 pending.jsonl 失败: %w", err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("关闭 pending.jsonl 失败: %w", err)
	}

	res, err := s.db.SQL().Exec(`UPDATE datasets SET pending_count = pending_count + 1 WHERE id = ?`, datasetID)
	if err != nil {
		if statErr == nil {
			if rf, rerr := os.OpenFile(pendingPath, os.O_WRONLY, 0o644); rerr == nil {
				_ = rf.Truncate(prevSize)
				_ = rf.Close()
			}
		}
		return fmt.Errorf("更新 pending_count 失败: %w", err)
	}
	if rows, _ := res.RowsAffected(); rows == 0 {
		if statErr == nil {
			if rf, rerr := os.OpenFile(pendingPath, os.O_WRONLY, 0o644); rerr == nil {
				_ = rf.Truncate(prevSize)
				_ = rf.Close()
			}
		}
		return errors.New("未找到对应的数据集记录")
	}
	return nil
}

// MergePendingAsNewVersion 汇总原数据集 train/valid/可选 test 与 pending.jsonl，
// 生成带 parent_dataset_id 的新不可变版本目录，并在新版本提交后清空原 pending.jsonl 与归零 pending_count。
func (s *Service) MergePendingAsNewVersion(datasetID, newName string, trainPct, validPct, testPct int, seed int64) (DatasetRecord, error) {
	if err := validateSplitPct(trainPct, validPct, testPct); err != nil {
		return DatasetRecord{}, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	orig, err := s.getByID(datasetID)
	if err != nil {
		return DatasetRecord{}, err
	}
	if orig.FormatType != FormatMessages {
		return DatasetRecord{}, errorsx.New(
			errorsx.CodeJSONLFormat,
			fmt.Sprintf("仅支持合并 messages 格式数据集的回流样本，当前格式为 %s。", orig.FormatType),
			"",
		)
	}

	pendingPath := filepath.Join(orig.DirPath, "pending.jsonl")
	pendingCount, err := countValidLinesIfExists(pendingPath, orig.FormatType)
	if err != nil {
		return DatasetRecord{}, err
	}
	if pendingCount == 0 {
		return DatasetRecord{}, errors.New("当前数据集没有待合并的回流样本")
	}

	id := newID()
	newDir, err := s.createDatasetDir(id)
	if err != nil {
		return DatasetRecord{}, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(newDir)
		}
	}()

	stagingPath := filepath.Join(newDir, ".merged_staging.jsonl")
	sources := []string{
		filepath.Join(orig.DirPath, "train.jsonl"),
		filepath.Join(orig.DirPath, "valid.jsonl"),
		filepath.Join(orig.DirPath, "test.jsonl"),
		pendingPath,
	}
	totalValid, err := concatValidatedJSONL(sources, stagingPath, orig.FormatType)
	if err != nil {
		return DatasetRecord{}, err
	}
	defer func() { _ = os.Remove(stagingPath) }()
	if totalValid == 0 {
		return DatasetRecord{}, errors.New("合并后没有有效训练样本")
	}

	trainCount, validCount, testCount, err := writeSplitFiles(
		stagingPath,
		newDir,
		orig.FormatType,
		totalValid,
		trainPct,
		validPct,
		testPct,
		seed,
	)
	if err != nil {
		return DatasetRecord{}, err
	}
	_ = os.Remove(stagingPath)

	trimmedName := strings.TrimSpace(newName)
	if trimmedName == "" {
		trimmedName = fmt.Sprintf("%s-%s", orig.Name, time.Now().Format("20060102-150405"))
	}

	newRec := DatasetRecord{
		ID:              id,
		Name:            trimmedName,
		ParentDatasetID: orig.ID,
		DirPath:         newDir,
		FormatType:      orig.FormatType,
		TrainCount:      trainCount,
		ValidCount:      validCount,
		TestCount:       testCount,
		PendingCount:    0,
		Status:          datasetStatusReady,
		CreatedAt:       time.Now().Unix(),
	}

	tx, err := s.db.SQL().Begin()
	if err != nil {
		return DatasetRecord{}, fmt.Errorf("开启合并事务失败: %w", err)
	}
	if _, err := tx.Exec(`
		INSERT INTO datasets (
			id, name, parent_dataset_id, dir_path, format_type,
			train_count, valid_count, test_count, pending_count,
			token_stats_json, status, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
	`,
		newRec.ID,
		newRec.Name,
		newRec.ParentDatasetID,
		newRec.DirPath,
		newRec.FormatType,
		newRec.TrainCount,
		newRec.ValidCount,
		newRec.TestCount,
		newRec.PendingCount,
		newRec.Status,
		newRec.CreatedAt,
	); err != nil {
		_ = tx.Rollback()
		return DatasetRecord{}, fmt.Errorf("写入新版本数据集失败: %w", err)
	}
	if _, err := tx.Exec(`UPDATE datasets SET pending_count = 0 WHERE id = ?`, orig.ID); err != nil {
		_ = tx.Rollback()
		return DatasetRecord{}, fmt.Errorf("归零原数据集 pending_count 失败: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return DatasetRecord{}, fmt.Errorf("提交合并事务失败: %w", err)
	}
	cleanup = false

	// 新版本文件与 DB 事务均已提交后，原子清空原 pending.jsonl
	if err := writeEmptyFileAtomic(pendingPath); err != nil {
		return newRec, fmt.Errorf("新版本已生成，但清空原 pending.jsonl 失败: %w", err)
	}
	return newRec, nil
}

// CreateMessagesDataset 使用多组对话快速创建新的 messages 数据集（供聊天回流快捷新建）。
func (s *Service) CreateMessagesDataset(name string, initialMessages [][]ChatTurn) (DatasetRecord, error) {
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		return DatasetRecord{}, errors.New("数据集名称不能为空")
	}
	if len(initialMessages) == 0 {
		return DatasetRecord{}, errors.New("初始对话列表不能为空")
	}
	for i, conv := range initialMessages {
		if err := ValidateChatTurns(conv); err != nil {
			return DatasetRecord{}, errorsx.New(
				errorsx.CodeJSONLFormat,
				fmt.Sprintf("第 %d 组对话不合法：%s", i+1, err.Error()),
				err.Error(),
			)
		}
	}

	id := newID()
	destDir, err := s.createDatasetDir(id)
	if err != nil {
		return DatasetRecord{}, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(destDir)
		}
	}()

	stagingPath := filepath.Join(destDir, ".init_staging.jsonl")
	sf, err := newSplitFileWriter(stagingPath)
	if err != nil {
		return DatasetRecord{}, fmt.Errorf("创建临时数据文件失败: %w", err)
	}
	for _, conv := range initialMessages {
		lineBytes, err := json.Marshal(struct {
			Messages []ChatTurn `json:"messages"`
		}{Messages: conv})
		if err != nil {
			sf.abort()
			return DatasetRecord{}, fmt.Errorf("序列化初始对话失败: %w", err)
		}
		if err := sf.writeLine(string(lineBytes)); err != nil {
			sf.abort()
			return DatasetRecord{}, err
		}
	}
	if err := sf.syncAndClose(); err != nil {
		return DatasetRecord{}, err
	}
	defer func() { _ = os.Remove(stagingPath) }()

	trainCount, validCount, testCount, err := writeSplitFiles(
		stagingPath,
		destDir,
		FormatMessages,
		len(initialMessages),
		90,
		10,
		0,
		42,
	)
	if err != nil {
		return DatasetRecord{}, err
	}
	_ = os.Remove(stagingPath)

	status := datasetStatusReady
	if len(initialMessages) == 1 {
		status = datasetStatusNeedsMoreSamples
	}

	rec := DatasetRecord{
		ID:           id,
		Name:         trimmedName,
		DirPath:      destDir,
		FormatType:   FormatMessages,
		TrainCount:   trainCount,
		ValidCount:   validCount,
		TestCount:    testCount,
		PendingCount: 0,
		Status:       status,
		CreatedAt:    time.Now().Unix(),
	}
	if err := s.insertDataset(rec); err != nil {
		return DatasetRecord{}, err
	}
	cleanup = false
	return rec, nil
}

// TokenStats 调用 tokenizer_helper.py 统计训练集 token 长度分布，并将结果持久化到 token_stats_json。
func (s *Service) TokenStats(ctx context.Context, datasetID, modelPath string, maxSeq int) (TokenStats, error) {
	if err := ctx.Err(); err != nil {
		return TokenStats{}, err
	}
	trimmedModel := strings.TrimSpace(modelPath)
	if trimmedModel == "" {
		return TokenStats{}, errors.New("模型路径不能为空")
	}
	if maxSeq <= 0 {
		maxSeq = defaultMaxSeq
	}

	rec, err := s.getByID(datasetID)
	if err != nil {
		return TokenStats{}, err
	}
	trainPath := filepath.Join(rec.DirPath, "train.jsonl")
	if err := requireRegularFile(trainPath, "train.jsonl"); err != nil {
		return TokenStats{}, err
	}

	stdout, err := s.runTokenizerHelper(ctx, []string{
		"stats",
		"--model", trimmedModel,
		"--data-file", trainPath,
		"--max-seq", strconv.Itoa(maxSeq),
	})
	if err != nil {
		return TokenStats{}, err
	}

	var stats TokenStats
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &stats); err != nil {
		return TokenStats{}, errorsx.Translate(string(stdout) + "\n" + err.Error())
	}

	rawJSON, err := json.Marshal(stats)
	if err != nil {
		return TokenStats{}, fmt.Errorf("序列化 token 统计结果失败: %w", err)
	}
	if _, err := s.db.SQL().Exec(`UPDATE datasets SET token_stats_json = ? WHERE id = ?`, string(rawJSON), datasetID); err != nil {
		return TokenStats{}, fmt.Errorf("保存 token 统计结果失败: %w", err)
	}
	return stats, nil
}

// PreviewChatTemplate 调用 tokenizer_helper.py 预览前 limit 条经 chat_template 渲染后的样本。
func (s *Service) PreviewChatTemplate(ctx context.Context, datasetID, modelPath string, limit int) ([]TemplatePreview, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	trimmedModel := strings.TrimSpace(modelPath)
	if trimmedModel == "" {
		return nil, errors.New("模型路径不能为空")
	}
	if limit <= 0 {
		limit = defaultPreviewRows
	}
	if limit > maxPreviewRows {
		limit = maxPreviewRows
	}

	rec, err := s.getByID(datasetID)
	if err != nil {
		return nil, err
	}
	trainPath := filepath.Join(rec.DirPath, "train.jsonl")
	if err := requireRegularFile(trainPath, "train.jsonl"); err != nil {
		return nil, err
	}

	stdout, err := s.runTokenizerHelper(ctx, []string{
		"preview",
		"--model", trimmedModel,
		"--data-file", trainPath,
		"--limit", strconv.Itoa(limit),
	})
	if err != nil {
		return nil, err
	}

	var payload struct {
		Items []TemplatePreview `json:"items"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &payload); err != nil {
		return nil, errorsx.Translate(string(stdout) + "\n" + err.Error())
	}
	if payload.Items == nil {
		payload.Items = make([]TemplatePreview, 0)
	}
	return payload.Items, nil
}

// List 返回全部数据集记录（按创建时间倒序）。
func (s *Service) List() ([]DatasetRecord, error) {
	rows, err := s.db.SQL().Query(`
		SELECT id, name, parent_dataset_id, dir_path, format_type,
		       train_count, valid_count, test_count, pending_count,
		       token_stats_json, status, created_at
		FROM datasets
		ORDER BY created_at DESC, rowid DESC
	`)
	if err != nil {
		return nil, fmt.Errorf("查询数据集列表失败: %w", err)
	}
	defer rows.Close()

	out := make([]DatasetRecord, 0)
	for rows.Next() {
		rec, err := scanDatasetRow(rows)
		if err != nil {
			return nil, fmt.Errorf("读取数据集记录失败: %w", err)
		}
		out = append(out, rec)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历数据集列表失败: %w", err)
	}
	return out, nil
}

// Rename 更新指定数据集的显示名称（不修改磁盘目录路径，确保历史训练引用稳定）。
func (s *Service) Rename(id, newName string) (DatasetRecord, error) {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return DatasetRecord{}, errors.New("数据集 ID 不能为空")
	}
	trimmedName := strings.TrimSpace(newName)
	if trimmedName == "" {
		return DatasetRecord{}, errors.New("数据集名称不能为空")
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	res, err := s.db.SQL().Exec(`UPDATE datasets SET name = ? WHERE id = ?`, trimmedName, trimmedID)
	if err != nil {
		return DatasetRecord{}, fmt.Errorf("重命名数据集失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err == nil && affected == 0 {
		return DatasetRecord{}, fmt.Errorf("未找到数据集记录: %s", trimmedID)
	}
	return s.getByID(trimmedID)
}

// Delete 删除指定数据集记录；deleteFiles 为 true 时同步删除其目录。
func (s *Service) Delete(id string, deleteFiles bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	rec, err := s.getByID(id)
	if err != nil {
		return err
	}
	if _, err := s.db.SQL().Exec(`DELETE FROM datasets WHERE id = ?`, id); err != nil {
		return fmt.Errorf("删除数据集记录失败: %w", err)
	}
	if deleteFiles && filepath.IsAbs(rec.DirPath) && filepath.Clean(rec.DirPath) != "/" {
		if err := os.RemoveAll(rec.DirPath); err != nil {
			return fmt.Errorf("删除数据集目录失败: %w", err)
		}
	}
	return nil
}

func (s *Service) runTokenizerHelper(ctx context.Context, args []string) ([]byte, error) {
	pythonPath, err := s.requireMLXPython()
	if err != nil {
		return nil, err
	}
	scriptPath, err := s.ensureTokenizerHelperScript()
	if err != nil {
		return nil, err
	}
	hfEnv, err := s.buildHFEnv()
	if err != nil {
		return nil, err
	}

	cmdArgs := append([]string{scriptPath}, args...)
	cmd := exec.CommandContext(ctx, pythonPath, cmdArgs...)
	env.HideCmdWindow(cmd)
	cmd.Env = hfEnv

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	runErr := cmd.Run()
	if errors.Is(ctx.Err(), context.Canceled) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return nil, ctx.Err()
	}

	trimmedOut := bytes.TrimSpace(stdout.Bytes())
	if len(trimmedOut) > 0 {
		var errPayload struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(trimmedOut, &errPayload) == nil && strings.TrimSpace(errPayload.Error) != "" {
			return nil, errorsx.Translate(errPayload.Error)
		}
	}

	if runErr != nil {
		raw := strings.TrimSpace(stderr.String())
		if len(trimmedOut) > 0 {
			if raw != "" {
				raw = string(trimmedOut) + "\n" + raw
			} else {
				raw = string(trimmedOut)
			}
		}
		if raw == "" {
			raw = runErr.Error()
		}
		return nil, errorsx.Translate(raw)
	}
	if len(trimmedOut) == 0 {
		return nil, errorsx.Translate("tokenizer_helper.py 未返回有效 JSON 输出\n" + stderr.String())
	}
	return trimmedOut, nil
}

func (s *Service) effectiveGOOS() string {
	if s.goos != "" {
		return s.goos
	}
	return runtime.GOOS
}

func (s *Service) requireMLXPython() (string, error) {
	var pyPath string
	isTorch := false
	if s.backendFn != nil {
		isTorch = strings.EqualFold(strings.TrimSpace(s.backendFn()), "torch")
	} else if s.envSvc != nil {
		isTorch = s.envSvc.Backend() == "torch"
	}
	switch {
	case s.runtimePythonFn != nil:
		pyPath = s.runtimePythonFn()
	case s.envSvc != nil:
		pyPath = s.envSvc.RuntimePythonPath()
	default:
		pyPath = filepath.Join(s.paths.MLXVenvDir, "bin", "python")
	}
	if !env.IsExecutableFileForOS(s.effectiveGOOS(), pyPath) {
		if isTorch {
			return "", errorsx.New(
				"torch_env_missing",
				"PyTorch 运行环境尚未就绪：请先前往「环境设置」完成运行时虚拟环境安装后重试。",
				"python not found or not executable: "+pyPath,
			)
		}
		return "", errorsx.New(
			"mlx_env_missing",
			"MLX 运行环境尚未就绪：请先前往「环境设置」完成 MLX 虚拟环境安装后重试。",
			"python not found or not executable: "+pyPath,
		)
	}
	return pyPath, nil
}

func (s *Service) ensureTokenizerHelperScript() (string, error) {
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return "", fmt.Errorf("同步 tokenizer_helper.py 失败: %w", err)
	}
	return filepath.Join(s.paths.ScriptsDir, "tokenizer_helper.py"), nil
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
	return envList, nil
}

func (s *Service) artifactsRoot() string {
	if s.settings != nil {
		if cfg, err := s.settings.Load(); err == nil && strings.TrimSpace(cfg.ArtifactsRoot) != "" {
			return cfg.ArtifactsRoot
		}
	}
	return s.paths.DefaultArtifactsDir
}

func (s *Service) createDatasetDir(id string) (string, error) {
	dir := filepath.Join(s.paths.DatasetsDir(s.artifactsRoot()), id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("创建数据集目录失败: %w", err)
	}
	return dir, nil
}

func (s *Service) insertDataset(rec DatasetRecord) error {
	var parent sql.NullString
	if rec.ParentDatasetID != "" {
		parent = sql.NullString{String: rec.ParentDatasetID, Valid: true}
	}
	var tokenStats sql.NullString
	if rec.TokenStatsJSON != "" {
		tokenStats = sql.NullString{String: rec.TokenStatsJSON, Valid: true}
	}
	_, err := s.db.SQL().Exec(`
		INSERT INTO datasets (
			id, name, parent_dataset_id, dir_path, format_type,
			train_count, valid_count, test_count, pending_count,
			token_stats_json, status, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`,
		rec.ID,
		rec.Name,
		parent,
		rec.DirPath,
		rec.FormatType,
		rec.TrainCount,
		rec.ValidCount,
		rec.TestCount,
		rec.PendingCount,
		tokenStats,
		rec.Status,
		rec.CreatedAt,
	)
	if err != nil {
		return fmt.Errorf("保存数据集记录失败: %w", err)
	}
	return nil
}

func (s *Service) getByID(id string) (DatasetRecord, error) {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return DatasetRecord{}, errors.New("数据集 ID 不能为空")
	}
	row := s.db.SQL().QueryRow(`
		SELECT id, name, parent_dataset_id, dir_path, format_type,
		       train_count, valid_count, test_count, pending_count,
		       token_stats_json, status, created_at
		FROM datasets
		WHERE id = ?
	`, trimmedID)
	rec, err := scanDatasetRow(row)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return DatasetRecord{}, errors.New("未找到对应的数据集记录")
		}
		return DatasetRecord{}, fmt.Errorf("查询数据集失败: %w", err)
	}
	return rec, nil
}

type rowScanner interface {
	Scan(dest ...any) error
}

func scanDatasetRow(r rowScanner) (DatasetRecord, error) {
	var (
		rec        DatasetRecord
		parent     sql.NullString
		tokenStats sql.NullString
	)
	if err := r.Scan(
		&rec.ID,
		&rec.Name,
		&parent,
		&rec.DirPath,
		&rec.FormatType,
		&rec.TrainCount,
		&rec.ValidCount,
		&rec.TestCount,
		&rec.PendingCount,
		&tokenStats,
		&rec.Status,
		&rec.CreatedAt,
	); err != nil {
		return DatasetRecord{}, err
	}
	if parent.Valid {
		rec.ParentDatasetID = parent.String
	}
	if tokenStats.Valid {
		rec.TokenStatsJSON = tokenStats.String
	}
	return rec, nil
}

func requireRegularFile(path, label string) error {
	info, err := os.Stat(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("缺少必需文件 %s", label)
		}
		return fmt.Errorf("访问 %s 失败: %w", label, err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%s 不是常规文件", label)
	}
	return nil
}

func copyCleanJSONL(srcPath, destPath, expectedFormat string) (int, error) {
	w, err := newSplitFileWriter(destPath)
	if err != nil {
		return 0, fmt.Errorf("创建目标文件失败: %w", err)
	}
	count := 0
	scanErr := scanJSONLLines(srcPath, func(lineNum int, line string) error {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return nil
		}
		rowFormat, reason := validateJSONLLine(trimmed, expectedFormat)
		if reason != "" {
			return errorsx.New(
				errorsx.CodeJSONLFormat,
				fmt.Sprintf("复制校验失败（第 %d 行）：%s", lineNum, reason),
				trimmed,
			)
		}
		outLine, err := normalizeLineForStorage(trimmed, rowFormat)
		if err != nil {
			return err
		}
		if err := w.writeLine(outLine); err != nil {
			return err
		}
		count++
		return nil
	})
	if scanErr != nil {
		w.abort()
		return 0, scanErr
	}
	if err := w.syncAndClose(); err != nil {
		return 0, fmt.Errorf("写入 %s 失败: %w", filepath.Base(destPath), err)
	}
	return count, nil
}

func countValidLinesIfExists(path, expectedFormat string) (int, error) {
	if _, err := os.Stat(path); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		return 0, fmt.Errorf("检查 %s 失败: %w", filepath.Base(path), err)
	}
	count := 0
	err := scanJSONLLines(path, func(lineNum int, line string) error {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return nil
		}
		if _, reason := validateJSONLLine(trimmed, expectedFormat); reason != "" {
			return errorsx.New(
				errorsx.CodeJSONLFormat,
				fmt.Sprintf("%s 第 %d 行校验失败：%s", filepath.Base(path), lineNum, reason),
				trimmed,
			)
		}
		count++
		return nil
	})
	return count, err
}

func concatValidatedJSONL(sources []string, destPath, expectedFormat string) (int, error) {
	w, err := newSplitFileWriter(destPath)
	if err != nil {
		return 0, fmt.Errorf("创建合并暂存文件失败: %w", err)
	}
	total := 0
	for _, src := range sources {
		if _, err := os.Stat(src); err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			w.abort()
			return 0, fmt.Errorf("读取 %s 失败: %w", filepath.Base(src), err)
		}
		scanErr := scanJSONLLines(src, func(lineNum int, line string) error {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" {
				return nil
			}
			if _, reason := validateJSONLLine(trimmed, expectedFormat); reason != "" {
				return errorsx.New(
					errorsx.CodeJSONLFormat,
					fmt.Sprintf("%s 第 %d 行校验失败：%s", filepath.Base(src), lineNum, reason),
					trimmed,
				)
			}
			if err := w.writeLine(trimmed); err != nil {
				return err
			}
			total++
			return nil
		})
		if scanErr != nil {
			w.abort()
			return 0, scanErr
		}
	}
	if err := w.syncAndClose(); err != nil {
		return 0, fmt.Errorf("写入合并暂存文件失败: %w", err)
	}
	return total, nil
}

func writeEmptyFileAtomic(targetPath string) error {
	dir := filepath.Dir(targetPath)
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(targetPath)+".*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, targetPath); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return nil
}

func formatLineErrors(errs []LineError) string {
	if len(errs) == 0 {
		return ""
	}
	limit := len(errs)
	if limit > 10 {
		limit = 10
	}
	parts := make([]string, 0, limit)
	for i := 0; i < limit; i++ {
		parts = append(parts, fmt.Sprintf("第 %d 行: %s", errs[i].Line, errs[i].Reason))
	}
	if len(errs) > limit {
		parts = append(parts, fmt.Sprintf("... 另有 %d 条错误", len(errs)-limit))
	}
	return strings.Join(parts, "\n")
}

func newID() string {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
