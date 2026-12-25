package dataset

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

var (
	reClosedThink   = regexp.MustCompile(`(?is)<think>.*?</think>\s*`)
	reUnclosedThink = regexp.MustCompile(`(?is)<think>.*$`)
)

// OptimizeOptions 定义面向小模型训练的 JSONL 清洗与精简选项。
type OptimizeOptions struct {
	StripThink    bool `json:"strip_think"`     // 去除 <think>...</think> 思考过程（含未闭合尾部）
	Deduplicate   bool `json:"deduplicate"`     // 按提问或文本内容精确去重（保留首条）
	MaxChars      int  `json:"max_chars"`       // 单条样本总字符上限（0 表示不限）
	MinAnswerChar int  `json:"min_answer_char"` // 最小回答字符数（0 表示仅过滤空白）
	ToMessages    bool `json:"to_messages"`     // 统一输出为标准 messages 格式（text 格式保持不变）
}

// OptimizeReport 汇总 JSONL 优化前后的条数与长度变化统计。
type OptimizeReport struct {
	FormatType       string  `json:"format_type"`
	TotalLines       int     `json:"total_lines"`
	KeptLines        int     `json:"kept_lines"`
	DroppedInvalid   int     `json:"dropped_invalid"`
	DroppedEmpty     int     `json:"dropped_empty"`
	DroppedDuplicate int     `json:"dropped_duplicate"`
	DroppedTooLong   int     `json:"dropped_too_long"`
	ThinkStripped    int     `json:"think_stripped"`
	BeforeAvgChars   float64 `json:"before_avg_chars"`
	AfterAvgChars    float64 `json:"after_avg_chars"`
	AfterMaxChars    int     `json:"after_max_chars"`
	OutputPath       string  `json:"output_path"`
}

// OptimizeJSONL 按小模型训练需求清洗 srcPath 中的 JSONL 并原子写入 destPath。
// 绝不修改源文件；支持 messages、text、prompt_completion 与 alpaca 四种输入格式。
func (s *Service) OptimizeJSONL(srcPath, destPath string, opts OptimizeOptions) (OptimizeReport, error) {
	trimmedSrc := strings.TrimSpace(srcPath)
	trimmedDest := strings.TrimSpace(destPath)
	if trimmedSrc == "" {
		return OptimizeReport{}, errors.New("源 JSONL 文件路径不能为空")
	}
	if trimmedDest == "" {
		return OptimizeReport{}, errors.New("输出文件路径不能为空")
	}

	absSrc, err := filepath.Abs(trimmedSrc)
	if err != nil {
		return OptimizeReport{}, fmt.Errorf("解析源文件路径失败: %w", err)
	}
	absDest, err := filepath.Abs(trimmedDest)
	if err != nil {
		return OptimizeReport{}, fmt.Errorf("解析输出文件路径失败: %w", err)
	}
	if filepath.Clean(absSrc) == filepath.Clean(absDest) {
		return OptimizeReport{}, errors.New("输出路径不能与源文件相同，请另存为新文件。")
	}
	if srcInfo, sErr := os.Stat(absSrc); sErr == nil {
		if dstInfo, dErr := os.Stat(absDest); dErr == nil && os.SameFile(srcInfo, dstInfo) {
			return OptimizeReport{}, errors.New("输出路径不能与源文件指向同一文件，请另存为新文件。")
		}
	}

	if opts.MaxChars < 0 {
		opts.MaxChars = 0
	}
	if opts.MinAnswerChar < 0 {
		opts.MinAnswerChar = 0
	}

	destDir := filepath.Dir(absDest)
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return OptimizeReport{}, fmt.Errorf("创建目标目录失败: %w", err)
	}

	tmp, err := os.CreateTemp(destDir, "."+filepath.Base(absDest)+".*.tmp")
	if err != nil {
		return OptimizeReport{}, fmt.Errorf("创建临时文件失败: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	bw := bufio.NewWriterSize(tmp, scannerInitBuf)
	seen := make(map[[32]byte]struct{})
	report := OptimizeReport{OutputPath: absDest}

	var (
		beforeValidCount int
		beforeCharsSum   int64
		afterCharsSum    int64
	)

	scanErr := scanJSONLLines(absSrc, func(_ int, line string) error {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return nil
		}
		report.TotalLines++

		rowFormat, reason := validateJSONLLine(trimmed, report.FormatType)
		if reason != "" {
			report.DroppedInvalid++
			return nil
		}
		if report.FormatType == "" {
			report.FormatType = rowFormat
		}

		outLine, beforeChars, afterChars, stats, err := optimizeJSONLLine(trimmed, rowFormat, opts, seen)
		if err != nil {
			return err
		}
		beforeValidCount++
		beforeCharsSum += int64(beforeChars)

		if stats.thinkStripped {
			report.ThinkStripped++
		}
		if stats.droppedDuplicate {
			report.DroppedDuplicate++
			return nil
		}
		if stats.droppedEmpty {
			report.DroppedEmpty++
			return nil
		}
		if stats.droppedTooLong {
			report.DroppedTooLong++
			return nil
		}

		if _, err := bw.WriteString(outLine); err != nil {
			return err
		}
		if err := bw.WriteByte('\n'); err != nil {
			return err
		}
		report.KeptLines++
		afterCharsSum += int64(afterChars)
		if afterChars > report.AfterMaxChars {
			report.AfterMaxChars = afterChars
		}
		return nil
	})
	if scanErr != nil {
		_ = tmp.Close()
		return OptimizeReport{}, scanErr
	}

	if err := bw.Flush(); err != nil {
		_ = tmp.Close()
		return OptimizeReport{}, fmt.Errorf("刷新优化文件失败: %w", err)
	}
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return OptimizeReport{}, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return OptimizeReport{}, fmt.Errorf("同步优化文件失败: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return OptimizeReport{}, fmt.Errorf("关闭优化文件失败: %w", err)
	}
	if err := os.Rename(tmpPath, absDest); err != nil {
		return OptimizeReport{}, fmt.Errorf("写入优化文件失败: %w", err)
	}
	cleanup = false

	if beforeValidCount > 0 {
		report.BeforeAvgChars = round1(float64(beforeCharsSum) / float64(beforeValidCount))
	}
	if report.KeptLines > 0 {
		report.AfterAvgChars = round1(float64(afterCharsSum) / float64(report.KeptLines))
	}
	return report, nil
}

type lineOptResult struct {
	thinkStripped    bool
	droppedDuplicate bool
	droppedEmpty     bool
	droppedTooLong   bool
}

func optimizeJSONLLine(
	trimmed, rowFormat string,
	opts OptimizeOptions,
	seen map[[32]byte]struct{},
) (outLine string, beforeChars int, afterChars int, res lineOptResult, err error) {
	switch rowFormat {
	case FormatAlpaca:
		var row struct {
			System      *string `json:"system"`
			Instruction string  `json:"instruction"`
			Input       *string `json:"input"`
			Output      string  `json:"output"`
		}
		if err = json.Unmarshal([]byte(trimmed), &row); err != nil {
			return "", 0, 0, res, fmt.Errorf("解析 Alpaca 行失败: %w", err)
		}
		sysVal := derefStr(row.System)
		inpVal := derefStr(row.Input)
		beforeChars = runeLen(sysVal) + runeLen(row.Instruction) + runeLen(inpVal) + runeLen(row.Output)

		if opts.Deduplicate {
			key := strings.TrimSpace(sysVal) + "\x00" + strings.TrimSpace(row.Instruction) + "\x00" + strings.TrimSpace(inpVal)
			if markDuplicate(seen, key) {
				res.droppedDuplicate = true
				return "", beforeChars, 0, res, nil
			}
		}

		outVal := row.Output
		if opts.StripThink {
			var stripped bool
			outVal, stripped = stripThinkTags(outVal)
			res.thinkStripped = stripped
		}
		if isAnswerTooShort(outVal, opts.MinAnswerChar) {
			res.droppedEmpty = true
			return "", beforeChars, 0, res, nil
		}

		afterChars = runeLen(sysVal) + runeLen(row.Instruction) + runeLen(inpVal) + runeLen(outVal)
		if opts.MaxChars > 0 && afterChars > opts.MaxChars {
			res.droppedTooLong = true
			return "", beforeChars, 0, res, nil
		}

		if opts.ToMessages {
			turns := make([]ChatTurn, 0, 3)
			if strings.TrimSpace(sysVal) != "" {
				turns = append(turns, ChatTurn{Role: "system", Content: sysVal})
			}
			userContent := row.Instruction
			if strings.TrimSpace(inpVal) != "" {
				userContent = row.Instruction + "\n\n" + inpVal
			}
			turns = append(turns, ChatTurn{Role: "user", Content: userContent})
			turns = append(turns, ChatTurn{Role: "assistant", Content: outVal})
			outLine, err = encodeJSONNoEscape(struct {
				Messages []ChatTurn `json:"messages"`
			}{Messages: turns})
			return outLine, beforeChars, afterChars, res, err
		}

		cleaned := struct {
			System      *string `json:"system,omitempty"`
			Instruction string  `json:"instruction"`
			Input       string  `json:"input"`
			Output      string  `json:"output"`
		}{
			Instruction: row.Instruction,
			Input:       inpVal,
			Output:      outVal,
		}
		if row.System != nil && strings.TrimSpace(*row.System) != "" {
			cleaned.System = row.System
		}
		outLine, err = encodeJSONNoEscape(cleaned)
		return outLine, beforeChars, afterChars, res, err

	case FormatMessages:
		var row struct {
			Messages []ChatTurn `json:"messages"`
		}
		if err = json.Unmarshal([]byte(trimmed), &row); err != nil {
			return "", 0, 0, res, fmt.Errorf("解析 messages 行失败: %w", err)
		}
		for _, m := range row.Messages {
			beforeChars += runeLen(m.Content)
		}

		if opts.Deduplicate {
			var promptParts []string
			for _, m := range row.Messages {
				if !strings.EqualFold(strings.TrimSpace(m.Role), "assistant") {
					promptParts = append(promptParts, strings.TrimSpace(m.Role)+":"+strings.TrimSpace(m.Content))
				}
			}
			if len(promptParts) == 0 {
				for _, m := range row.Messages {
					promptParts = append(promptParts, strings.TrimSpace(m.Role)+":"+strings.TrimSpace(m.Content))
				}
			}
			if markDuplicate(seen, strings.Join(promptParts, "\x00")) {
				res.droppedDuplicate = true
				return "", beforeChars, 0, res, nil
			}
		}

		hasAssistant := false
		assistantValid := false
		for i := range row.Messages {
			if strings.EqualFold(strings.TrimSpace(row.Messages[i].Role), "assistant") {
				hasAssistant = true
				if opts.StripThink {
					next, stripped := stripThinkTags(row.Messages[i].Content)
					if stripped {
						res.thinkStripped = true
					}
					row.Messages[i].Content = next
				}
				if !isAnswerTooShort(row.Messages[i].Content, opts.MinAnswerChar) {
					assistantValid = true
				}
			}
		}
		if hasAssistant && !assistantValid {
			res.droppedEmpty = true
			return "", beforeChars, 0, res, nil
		}

		for _, m := range row.Messages {
			afterChars += runeLen(m.Content)
		}
		if opts.MaxChars > 0 && afterChars > opts.MaxChars {
			res.droppedTooLong = true
			return "", beforeChars, 0, res, nil
		}

		outLine, err = encodeJSONNoEscape(struct {
			Messages []ChatTurn `json:"messages"`
		}{Messages: row.Messages})
		return outLine, beforeChars, afterChars, res, err

	case FormatPromptCompletion:
		var row struct {
			Prompt     string `json:"prompt"`
			Completion string `json:"completion"`
		}
		if err = json.Unmarshal([]byte(trimmed), &row); err != nil {
			return "", 0, 0, res, fmt.Errorf("解析 prompt_completion 行失败: %w", err)
		}
		beforeChars = runeLen(row.Prompt) + runeLen(row.Completion)

		if opts.Deduplicate && markDuplicate(seen, strings.TrimSpace(row.Prompt)) {
			res.droppedDuplicate = true
			return "", beforeChars, 0, res, nil
		}

		compVal := row.Completion
		if opts.StripThink {
			var stripped bool
			compVal, stripped = stripThinkTags(compVal)
			res.thinkStripped = stripped
		}
		if isAnswerTooShort(compVal, opts.MinAnswerChar) {
			res.droppedEmpty = true
			return "", beforeChars, 0, res, nil
		}

		afterChars = runeLen(row.Prompt) + runeLen(compVal)
		if opts.MaxChars > 0 && afterChars > opts.MaxChars {
			res.droppedTooLong = true
			return "", beforeChars, 0, res, nil
		}

		if opts.ToMessages {
			turns := []ChatTurn{
				{Role: "user", Content: row.Prompt},
				{Role: "assistant", Content: compVal},
			}
			outLine, err = encodeJSONNoEscape(struct {
				Messages []ChatTurn `json:"messages"`
			}{Messages: turns})
			return outLine, beforeChars, afterChars, res, err
		}

		outLine, err = encodeJSONNoEscape(struct {
			Prompt     string `json:"prompt"`
			Completion string `json:"completion"`
		}{Prompt: row.Prompt, Completion: compVal})
		return outLine, beforeChars, afterChars, res, err

	default: // FormatText
		var row struct {
			Text string `json:"text"`
		}
		if err = json.Unmarshal([]byte(trimmed), &row); err != nil {
			return "", 0, 0, res, fmt.Errorf("解析 text 行失败: %w", err)
		}
		beforeChars = runeLen(row.Text)

		if opts.Deduplicate && markDuplicate(seen, strings.TrimSpace(row.Text)) {
			res.droppedDuplicate = true
			return "", beforeChars, 0, res, nil
		}

		textVal := row.Text
		if opts.StripThink {
			var stripped bool
			textVal, stripped = stripThinkTags(textVal)
			res.thinkStripped = stripped
		}
		if isAnswerTooShort(textVal, opts.MinAnswerChar) {
			res.droppedEmpty = true
			return "", beforeChars, 0, res, nil
		}

		afterChars = runeLen(textVal)
		if opts.MaxChars > 0 && afterChars > opts.MaxChars {
			res.droppedTooLong = true
			return "", beforeChars, 0, res, nil
		}

		outLine, err = encodeJSONNoEscape(struct {
			Text string `json:"text"`
		}{Text: textVal})
		return outLine, beforeChars, afterChars, res, err
	}
}

func stripThinkTags(s string) (string, bool) {
	cleaned := reClosedThink.ReplaceAllString(s, "")
	if reUnclosedThink.MatchString(cleaned) {
		cleaned = reUnclosedThink.ReplaceAllString(cleaned, "")
	}
	cleaned = strings.TrimSpace(cleaned)
	changed := cleaned != strings.TrimSpace(s) && strings.Contains(strings.ToLower(s), "<think>")
	return cleaned, changed
}

func isAnswerTooShort(s string, minChars int) bool {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return true
	}
	if minChars > 0 && utf8.RuneCountInString(trimmed) < minChars {
		return true
	}
	return false
}

func markDuplicate(seen map[[32]byte]struct{}, key string) bool {
	sum := sha256.Sum256([]byte(key))
	if _, exists := seen[sum]; exists {
		return true
	}
	seen[sum] = struct{}{}
	return false
}

func encodeJSONNoEscape(v any) (string, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", fmt.Errorf("序列化 JSON 行失败: %w", err)
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}

func derefStr(p *string) string {
	if p == nil {
		return ""
	}
	return *p
}

func runeLen(s string) int {
	return utf8.RuneCountInString(s)
}

func round1(v float64) float64 {
	return float64(int(v*10+0.5)) / 10
}
