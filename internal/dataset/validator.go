package dataset

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

const (
	// FormatMessages 表示对话格式（{"messages":[{"role":"...","content":"..."}]}）。
	FormatMessages = "messages"
	// FormatText 表示纯文本格式（{"text":"..."}）。
	FormatText = "text"
	// FormatPromptCompletion 表示问答对格式（{"prompt":"...","completion":"..."}）。
	FormatPromptCompletion = "prompt_completion"
	// FormatAlpaca 表示 Alpaca 指令微调格式（{"instruction":"...","input":"...","output":"..."}，可选 "system"；导入时自动转换为 messages）。
	FormatAlpaca = "alpaca"

	scannerInitBuf = 64 * 1024
	scannerMaxBuf  = 10 << 20 // 10 MB 单行缓冲
	maxSampleRows  = 5
	maxRawPreview  = 400
)

// ChatTurn 表示多轮对话中的单条消息（供聊天回流与数据集复用）。
type ChatTurn struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// LineError 描述 JSONL 文件中单行校验失败的原因与原始行号（1-based）。
type LineError struct {
	Line   int    `json:"line"`
	Reason string `json:"reason"`
	Raw    string `json:"raw"`
}

// ValidationReport 描述 JSONL 文件的校验报告。
type ValidationReport struct {
	FormatType string      `json:"format_type"`
	TotalLines int         `json:"total_lines"`
	ValidLines int         `json:"valid_lines"`
	BlankLines int         `json:"blank_lines"`
	Errors     []LineError `json:"errors"`
	SampleRows []string    `json:"sample_rows"`
}

// ValidateFile 逐行校验 JSONL 文件，自动去除首行 UTF-8 BOM、兼容 CRLF、跳过空行，
// 严格保留错误行的真实 1-based 文件行号，并拒绝混用 schema 或非法字段类型。
func ValidateFile(path string) (ValidationReport, error) {
	report := ValidationReport{
		Errors:     make([]LineError, 0),
		SampleRows: make([]string, 0),
	}

	err := scanJSONLLines(path, func(lineNum int, line string) error {
		report.TotalLines++
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			report.BlankLines++
			return nil
		}

		rowFormat, reason := validateJSONLLine(trimmed, report.FormatType)
		if reason != "" {
			report.Errors = append(report.Errors, LineError{
				Line:   lineNum,
				Reason: reason,
				Raw:    truncateRunes(trimmed, maxRawPreview),
			})
			return nil
		}

		if report.FormatType == "" {
			report.FormatType = rowFormat
		}
		report.ValidLines++
		if len(report.SampleRows) < maxSampleRows {
			report.SampleRows = append(report.SampleRows, trimmed)
		}
		return nil
	})
	if err != nil {
		return ValidationReport{}, err
	}
	return report, nil
}

// ValidateChatTurns 校验对话轮次切片（用于回流追加与快捷新建 messages 数据集）。
func ValidateChatTurns(turns []ChatTurn) error {
	if len(turns) == 0 {
		return errors.New("对话消息列表不能为空")
	}
	for i, turn := range turns {
		if strings.TrimSpace(turn.Role) == "" {
			return fmt.Errorf("第 %d 条消息的 role 不能为空", i+1)
		}
	}
	return nil
}

func scanJSONLLines(path string, fn func(lineNum int, line string) error) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("打开 JSONL 文件失败: %w", err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, scannerInitBuf), scannerMaxBuf)

	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := scanner.Text()
		if lineNum == 1 {
			// 去除首行 UTF-8 BOM（\xEF\xBB\xBF），不影响真实行号
			line = strings.TrimPrefix(line, "\uFEFF")
		}
		// 兼容异常残留 \r（常规 \r\n 已由 ScanLines 剥离）
		line = strings.TrimRight(line, "\r")
		if err := fn(lineNum, line); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil {
		if errors.Is(err, bufio.ErrTooLong) {
			return fmt.Errorf("读取 JSONL 文件失败：单行内容超过 10 MB 限制: %w", err)
		}
		return fmt.Errorf("读取 JSONL 文件失败: %w", err)
	}
	return nil
}

func validateJSONLLine(trimmed, expectedFormat string) (string, string) {
	if !utf8.ValidString(trimmed) {
		return "", "包含非法 UTF-8 字节序列，请将文件转换为 UTF-8 编码"
	}

	var obj map[string]json.RawMessage
	if err := json.Unmarshal([]byte(trimmed), &obj); err != nil {
		return "", fmt.Sprintf("JSON 解析失败：%s", err.Error())
	}
	if obj == nil {
		return "", "每行必须是 JSON 对象（不能是 null、数组或基础类型）"
	}

	_, hasMessages := obj["messages"]
	_, hasText := obj["text"]
	_, hasPrompt := obj["prompt"]
	_, hasCompletion := obj["completion"]
	hasPC := hasPrompt || hasCompletion
	_, hasInstruction := obj["instruction"]
	_, hasOutput := obj["output"]
	hasAlpaca := hasInstruction || hasOutput

	schemaCount := 0
	if hasMessages {
		schemaCount++
	}
	if hasText {
		schemaCount++
	}
	if hasPC {
		schemaCount++
	}
	if hasAlpaca {
		schemaCount++
	}

	if schemaCount == 0 {
		return "", "无法识别的数据格式：每行必须包含 messages、text、prompt+completion 或 instruction+output（Alpaca）字段"
	}
	if schemaCount > 1 {
		return "", "格式混用：同一行不能同时包含 messages、text、prompt/completion 或 instruction/output（Alpaca）字段"
	}

	var rowFormat string
	var reason string

	switch {
	case hasMessages:
		rowFormat = FormatMessages
		reason = validateMessagesField(obj["messages"])
	case hasText:
		rowFormat = FormatText
		reason = validateTextField(obj["text"])
	case hasPC:
		rowFormat = FormatPromptCompletion
		reason = validatePromptCompletionFields(obj, hasPrompt, hasCompletion)
	case hasAlpaca:
		rowFormat = FormatAlpaca
		reason = validateAlpacaFields(obj, hasInstruction, hasOutput)
	}

	if reason != "" {
		return "", reason
	}
	if expectedFormat != "" && rowFormat != expectedFormat {
		return "", fmt.Sprintf("格式混用：文件已识别为 %s，当前行为 %s", expectedFormat, rowFormat)
	}
	return rowFormat, ""
}

func validateMessagesField(raw json.RawMessage) string {
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return "messages 字段必须是 JSON 数组"
	}
	if arr == nil {
		return "messages 字段必须是 JSON 数组（不能为 null）"
	}
	if len(arr) == 0 {
		return "messages 数组不能为空，至少需要包含 1 条消息"
	}

	for i, item := range arr {
		var msg map[string]json.RawMessage
		if err := json.Unmarshal(item, &msg); err != nil || msg == nil {
			return fmt.Sprintf("messages[%d] 必须是 JSON 对象", i)
		}

		rawRole, hasRole := msg["role"]
		if !hasRole {
			return fmt.Sprintf("messages[%d] 缺少必填字段 role", i)
		}
		var role *string
		if err := json.Unmarshal(rawRole, &role); err != nil || role == nil {
			return fmt.Sprintf("messages[%d].role 必须是字符串类型", i)
		}
		if strings.TrimSpace(*role) == "" {
			return fmt.Sprintf("messages[%d].role 不能为空字符串", i)
		}

		rawContent, hasContent := msg["content"]
		if !hasContent {
			return fmt.Sprintf("messages[%d] 缺少必填字段 content", i)
		}
		var content *string
		if err := json.Unmarshal(rawContent, &content); err != nil {
			return fmt.Sprintf("messages[%d].content 必须是字符串类型", i)
		}
		if content == nil {
			return fmt.Sprintf("messages[%d].content 必须是字符串类型（不能为 null）", i)
		}
	}
	return ""
}

func validateTextField(raw json.RawMessage) string {
	var text *string
	if err := json.Unmarshal(raw, &text); err != nil {
		return "text 字段必须是字符串类型"
	}
	if text == nil {
		return "text 字段必须是字符串类型（不能为 null）"
	}
	if strings.TrimSpace(*text) == "" {
		return "text 字段不能为空"
	}
	return ""
}

func validatePromptCompletionFields(obj map[string]json.RawMessage, hasPrompt, hasCompletion bool) string {
	if !hasPrompt {
		return "prompt_completion 格式缺少必填字段 prompt"
	}
	if !hasCompletion {
		return "prompt_completion 格式缺少必填字段 completion"
	}
	var prompt *string
	if err := json.Unmarshal(obj["prompt"], &prompt); err != nil || prompt == nil {
		return "prompt 字段必须是字符串类型"
	}
	var completion *string
	if err := json.Unmarshal(obj["completion"], &completion); err != nil || completion == nil {
		return "completion 字段必须是字符串类型"
	}
	return ""
}

func validateAlpacaFields(obj map[string]json.RawMessage, hasInstruction, hasOutput bool) string {
	if !hasInstruction {
		return "alpaca 格式缺少必填字段 instruction"
	}
	if !hasOutput {
		return "alpaca 格式缺少必填字段 output"
	}
	var instruction *string
	if err := json.Unmarshal(obj["instruction"], &instruction); err != nil || instruction == nil {
		return "instruction 字段必须是字符串类型"
	}
	if strings.TrimSpace(*instruction) == "" {
		return "instruction 字段不能为空"
	}
	if rawInput, hasInput := obj["input"]; hasInput {
		var input *string
		if err := json.Unmarshal(rawInput, &input); err != nil {
			return "input 字段必须是字符串类型"
		}
	}
	if rawSystem, hasSystem := obj["system"]; hasSystem {
		var system *string
		if err := json.Unmarshal(rawSystem, &system); err != nil {
			return "system 字段必须是字符串类型"
		}
	}
	var output *string
	if err := json.Unmarshal(obj["output"], &output); err != nil || output == nil {
		return "output 字段必须是字符串类型"
	}
	if strings.TrimSpace(*output) == "" {
		return "output 字段不能为空"
	}
	return ""
}

// storedFormatType 返回写入受管理数据集目录后落盘的格式类型。
// Alpaca 在导入时会自动转换为标准 messages，因此对外记录为 FormatMessages，
// 保证 mlx-lm、PyTorch、Tokenizer 预览与聊天回流均保持统一契约。
func storedFormatType(formatType string) string {
	if formatType == FormatAlpaca {
		return FormatMessages
	}
	return formatType
}

// normalizeLineForStorage 在写入受管理数据集时将 Alpaca 行转换为 messages JSONL，
// 并关闭 HTML 转义以保留 <think> 等标签的原始字符形态。
func normalizeLineForStorage(trimmed, rowFormat string) (string, error) {
	if rowFormat != FormatAlpaca {
		return trimmed, nil
	}
	return convertAlpacaLineToMessages(trimmed)
}

func convertAlpacaLineToMessages(trimmed string) (string, error) {
	var row struct {
		System      *string `json:"system"`
		Instruction string  `json:"instruction"`
		Input       *string `json:"input"`
		Output      string  `json:"output"`
	}
	if err := json.Unmarshal([]byte(trimmed), &row); err != nil {
		return "", fmt.Errorf("解析 Alpaca 行失败: %w", err)
	}

	turns := make([]ChatTurn, 0, 3)
	if row.System != nil && strings.TrimSpace(*row.System) != "" {
		turns = append(turns, ChatTurn{Role: "system", Content: *row.System})
	}
	userContent := row.Instruction
	if row.Input != nil && strings.TrimSpace(*row.Input) != "" {
		userContent = row.Instruction + "\n\n" + *row.Input
	}
	turns = append(turns, ChatTurn{Role: "user", Content: userContent})
	turns = append(turns, ChatTurn{Role: "assistant", Content: row.Output})

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(struct {
		Messages []ChatTurn `json:"messages"`
	}{Messages: turns}); err != nil {
		return "", fmt.Errorf("序列化 messages 行失败: %w", err)
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}

func truncateRunes(s string, limit int) string {
	if limit <= 0 || utf8.RuneCountInString(s) <= limit {
		return s
	}
	runes := []rune(s)
	return string(runes[:limit]) + "..."
}
