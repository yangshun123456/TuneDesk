package dataset

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOptimizeJSONL_AlpacaStripThinkDedupAndLimits(t *testing.T) {
	svc, _, _ := newTestService(t)
	tmp := t.TempDir()
	src := filepath.Join(tmp, "raw.jsonl")
	dest := filepath.Join(tmp, "opt.jsonl")

	// 1. 合法带 <think> 的 Alpaca 样本
	// 2. 与第 1 条重复（相同 instruction+input）
	// 3. 剥离 <think> 后回答变为空 -> 应计入 dropped_empty
	// 4. 未闭合 <think> 尾部（含前面正常回答）-> 剥离尾部保留前面
	// 5. 回答过短（< MinAnswerChar）-> 应计入 dropped_empty
	// 6. 总字符超 MaxChars -> 应计入 dropped_too_long
	// 7. 合法含 system + input -> 转换为 messages
	// 8. 非法 JSON -> 应计入 dropped_invalid
	lines := []string{
		`{"instruction":"问题A","input":"","output":"<think>长思考过程长思考过程</think>\n这是完整的最终回答A"}`,
		`{"instruction":"问题A","input":"","output":"<think>另一段思考</think>\n重复问题的回答"}`,
		`{"instruction":"纯思考无答案","input":"","output":"<think>只有思考没有答案</think>   "}`,
		`{"instruction":"未闭合思考","input":"","output":"正常开头回答内容比较长\n<think>没写完的思考尾部"}`,
		`{"instruction":"短答问题","input":"","output":"好"}`,
		`{"instruction":"超长问题","input":"","output":"` + strings.Repeat("长", 120) + `"}`,
		`{"system":"你是助手","instruction":"翻译","input":"早安","output":"Good morning everyone!"}`,
		`{bad json`,
	}
	if err := os.WriteFile(src, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	opts := OptimizeOptions{
		StripThink:    true,
		Deduplicate:   true,
		MaxChars:      100,
		MinAnswerChar: 5,
		ToMessages:    true,
	}
	rep, err := svc.OptimizeJSONL(src, dest, opts)
	if err != nil {
		t.Fatalf("OptimizeJSONL failed: %v", err)
	}

	if rep.FormatType != FormatAlpaca {
		t.Fatalf("FormatType = %q, want %q", rep.FormatType, FormatAlpaca)
	}
	if rep.TotalLines != 8 || rep.KeptLines != 3 {
		t.Fatalf("unexpected counts: %+v", rep)
	}
	if rep.DroppedInvalid != 1 {
		t.Fatalf("DroppedInvalid = %d, want 1", rep.DroppedInvalid)
	}
	if rep.DroppedDuplicate != 1 {
		t.Fatalf("DroppedDuplicate = %d, want 1", rep.DroppedDuplicate)
	}
	if rep.DroppedEmpty != 2 {
		t.Fatalf("DroppedEmpty = %d, want 2 (empty after think + too short)", rep.DroppedEmpty)
	}
	if rep.DroppedTooLong != 1 {
		t.Fatalf("DroppedTooLong = %d, want 1", rep.DroppedTooLong)
	}
	if rep.ThinkStripped != 3 {
		t.Fatalf("ThinkStripped = %d, want 3 (row1, row3, row4)", rep.ThinkStripped)
	}
	if rep.AfterAvgChars >= rep.BeforeAvgChars {
		t.Fatalf("expected AfterAvgChars < BeforeAvgChars, got before=%.1f after=%.1f", rep.BeforeAvgChars, rep.AfterAvgChars)
	}
	if rep.AfterMaxChars > 100 {
		t.Fatalf("AfterMaxChars = %d, want <= 100", rep.AfterMaxChars)
	}

	// 验证落盘内容全部为合法 messages，且无 <think> 与 HTML 转义
	valRep, err := ValidateFile(dest)
	if err != nil {
		t.Fatalf("ValidateFile(dest): %v", err)
	}
	if valRep.FormatType != FormatMessages || valRep.ValidLines != 3 || len(valRep.Errors) != 0 {
		t.Fatalf("unexpected validated output: %+v", valRep)
	}
	data, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	content := string(data)
	if strings.Contains(content, "<think>") || strings.Contains(content, "</think>") {
		t.Fatalf("expected all <think> stripped, got:\n%s", content)
	}
	if !strings.Contains(content, "这是完整的最终回答A") || !strings.Contains(content, "正常开头回答内容比较长") {
		t.Fatalf("missing expected kept answers:\n%s", content)
	}
	rows := strings.Split(strings.TrimSpace(content), "\n")
	var last struct {
		Messages []ChatTurn `json:"messages"`
	}
	if err := json.Unmarshal([]byte(rows[2]), &last); err != nil {
		t.Fatal(err)
	}
	if len(last.Messages) != 3 || last.Messages[0].Role != "system" || last.Messages[1].Content != "翻译\n\n早安" {
		t.Fatalf("unexpected converted system+input row: %+v", last.Messages)
	}
}

func TestOptimizeJSONL_SamePathRejectedAndMessagesPreserveFormat(t *testing.T) {
	svc, _, _ := newTestService(t)
	tmp := t.TempDir()
	src := filepath.Join(tmp, "msgs.jsonl")
	raw := strings.Join([]string{
		`{"messages":[{"role":"user","content":"Q1"},{"role":"assistant","content":"<think>t1</think>\nA1 reply"}]}`,
		`{"messages":[{"role":"user","content":"Q1"},{"role":"assistant","content":"<think>t2</think>\nA1 dup"}]}`,
	}, "\n") + "\n"
	if err := os.WriteFile(src, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := svc.OptimizeJSONL(src, src, OptimizeOptions{StripThink: true}); err == nil {
		t.Fatal("expected error when srcPath equals destPath")
	}

	dest := filepath.Join(tmp, "msgs-opt.jsonl")
	rep, err := svc.OptimizeJSONL(src, dest, OptimizeOptions{StripThink: true, Deduplicate: true, ToMessages: false})
	if err != nil {
		t.Fatalf("OptimizeJSONL messages failed: %v", err)
	}
	if rep.KeptLines != 1 || rep.DroppedDuplicate != 1 || rep.ThinkStripped != 1 {
		t.Fatalf("unexpected report: %+v", rep)
	}
}

func TestOptimizeJSONL_StripThinkDoesNotTouchPromptCompletionKeepSchema(t *testing.T) {
	svc, _, _ := newTestService(t)
	tmp := t.TempDir()
	src := filepath.Join(tmp, "pc.jsonl")
	dest := filepath.Join(tmp, "pc-opt.jsonl")
	if err := os.WriteFile(src, []byte(`{"prompt":"提问","completion":"<think>想一想</think>答案是42"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := svc.OptimizeJSONL(src, dest, OptimizeOptions{StripThink: true, ToMessages: false})
	if err != nil {
		t.Fatalf("OptimizeJSONL pc failed: %v", err)
	}
	if rep.KeptLines != 1 || rep.ThinkStripped != 1 {
		t.Fatalf("unexpected report: %+v", rep)
	}
	data, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"prompt":"提问"`) || !strings.Contains(string(data), `"completion":"答案是42"`) {
		t.Fatalf("unexpected pc output: %s", string(data))
	}
}
