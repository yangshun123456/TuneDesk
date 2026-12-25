package dataset

import (
	"bufio"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
)

const (
	splitTrain uint8 = 0
	splitValid uint8 = 1
	splitTest  uint8 = 2
)

func validateSplitPct(trainPct, validPct, testPct int) error {
	if trainPct < 0 || validPct < 0 || testPct < 0 {
		return errors.New("切分比例不能为负数")
	}
	if trainPct+validPct+testPct != 100 {
		return fmt.Errorf("切分比例之和必须为 100%%，当前为 %d%%", trainPct+validPct+testPct)
	}
	if trainPct == 0 {
		return errors.New("训练集比例 trainPct 必须大于 0")
	}
	return nil
}

// SplitIndices 按指定比例与随机种子对 [0, total) 进行可复现洗牌与切分。
func SplitIndices(total, trainPct, validPct, testPct int, seed int64) (trainIdx, validIdx, testIdx []int, err error) {
	if err := validateSplitPct(trainPct, validPct, testPct); err != nil {
		return nil, nil, nil, err
	}
	if total < 0 {
		return nil, nil, nil, errors.New("样本总数不能为负数")
	}
	if total == 0 {
		return nil, nil, nil, nil
	}

	perm := make([]int, total)
	for i := range perm {
		perm[i] = i
	}
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(total, func(i, j int) {
		perm[i], perm[j] = perm[j], perm[i]
	})

	validCount := 0
	testCount := 0
	if validPct > 0 {
		validCount = int(math.Round(float64(total) * float64(validPct) / 100.0))
	}
	if testPct > 0 {
		testCount = int(math.Round(float64(total) * float64(testPct) / 100.0))
	}

	for validCount+testCount > total {
		if validCount >= testCount && validCount > 0 {
			validCount--
		} else if testCount > 0 {
			testCount--
		}
	}
	if trainPct > 0 && validCount+testCount == total {
		if validCount >= testCount && validCount > 0 {
			validCount--
		} else if testCount > 0 {
			testCount--
		}
	}
	trainCount := total - validCount - testCount
	if validPct > 0 && total >= 2 && validCount == 0 {
		if trainCount > 1 {
			validCount = 1
			trainCount--
		} else if testCount > 0 {
			validCount = 1
			testCount--
		}
	}

	trainIdx = append([]int(nil), perm[:trainCount]...)
	validIdx = append([]int(nil), perm[trainCount:trainCount+validCount]...)
	testIdx = append([]int(nil), perm[trainCount+validCount:]...)
	return trainIdx, validIdx, testIdx, nil
}

type splitFileWriter struct {
	file   *os.File
	writer *bufio.Writer
}

func newSplitFileWriter(path string) (*splitFileWriter, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, err
	}
	return &splitFileWriter{
		file:   f,
		writer: bufio.NewWriterSize(f, scannerInitBuf),
	}, nil
}

func (w *splitFileWriter) writeLine(line string) error {
	if _, err := w.writer.WriteString(line); err != nil {
		return err
	}
	return w.writer.WriteByte('\n')
}

func (w *splitFileWriter) syncAndClose() error {
	flushErr := w.writer.Flush()
	syncErr := w.file.Sync()
	closeErr := w.file.Close()
	if flushErr != nil {
		return flushErr
	}
	if syncErr != nil {
		return syncErr
	}
	return closeErr
}

func (w *splitFileWriter) abort() {
	if w != nil && w.file != nil {
		_ = w.file.Close()
	}
}

// writeSplitFiles 按指定格式与比例流式切分 srcPath 中的有效行，写入 destDir 下的
// train.jsonl、valid.jsonl 及可选 test.jsonl（仅 testPct > 0 时生成）。
func writeSplitFiles(srcPath, destDir, formatType string, totalValid, trainPct, validPct, testPct int, seed int64) (trainCount, validCount, testCount int, err error) {
	trainIdx, validIdx, testIdx, err := SplitIndices(totalValid, trainPct, validPct, testPct, seed)
	if err != nil {
		return 0, 0, 0, err
	}

	assign := make([]uint8, totalValid)
	for _, i := range trainIdx {
		assign[i] = splitTrain
	}
	for _, i := range validIdx {
		assign[i] = splitValid
	}
	for _, i := range testIdx {
		assign[i] = splitTest
	}

	trainW, err := newSplitFileWriter(filepath.Join(destDir, "train.jsonl"))
	if err != nil {
		return 0, 0, 0, fmt.Errorf("创建 train.jsonl 失败: %w", err)
	}
	validW, err := newSplitFileWriter(filepath.Join(destDir, "valid.jsonl"))
	if err != nil {
		trainW.abort()
		return 0, 0, 0, fmt.Errorf("创建 valid.jsonl 失败: %w", err)
	}
	var testW *splitFileWriter
	if testPct > 0 {
		testW, err = newSplitFileWriter(filepath.Join(destDir, "test.jsonl"))
		if err != nil {
			trainW.abort()
			validW.abort()
			return 0, 0, 0, fmt.Errorf("创建 test.jsonl 失败: %w", err)
		}
	}

	abortAll := func() {
		trainW.abort()
		validW.abort()
		testW.abort()
	}

	ordinal := 0
	scanErr := scanJSONLLines(srcPath, func(_ int, line string) error {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return nil
		}
		rowFormat, reason := validateJSONLLine(trimmed, formatType)
		if reason != "" {
			return nil
		}
		outLine, err := normalizeLineForStorage(trimmed, rowFormat)
		if err != nil {
			return err
		}
		if ordinal >= len(assign) {
			return errors.New("切分写入时有效行数发生变化，请重试")
		}
		target := assign[ordinal]
		ordinal++

		switch target {
		case splitTrain:
			if err := trainW.writeLine(outLine); err != nil {
				return err
			}
			trainCount++
		case splitValid:
			if err := validW.writeLine(outLine); err != nil {
				return err
			}
			validCount++
		case splitTest:
			if testW == nil {
				return errors.New("内部错误：test.jsonl 写入器未初始化")
			}
			if err := testW.writeLine(outLine); err != nil {
				return err
			}
			testCount++
		}
		return nil
	})
	if scanErr != nil {
		abortAll()
		return 0, 0, 0, scanErr
	}

	if err := trainW.syncAndClose(); err != nil {
		validW.abort()
		testW.abort()
		return 0, 0, 0, fmt.Errorf("写入 train.jsonl 失败: %w", err)
	}
	if err := validW.syncAndClose(); err != nil {
		testW.abort()
		return 0, 0, 0, fmt.Errorf("写入 valid.jsonl 失败: %w", err)
	}
	if testW != nil {
		if err := testW.syncAndClose(); err != nil {
			return 0, 0, 0, fmt.Errorf("写入 test.jsonl 失败: %w", err)
		}
	}
	return trainCount, validCount, testCount, nil
}
