package dataset

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode"
)

func containsHan(s string) bool {
	for _, r := range s {
		if unicode.Is(unicode.Han, r) {
			return true
		}
	}
	return false
}

func TestValidateFile_BOM_CRLF_BlankLines_ErrorsAndLineNumbers(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "mixed_dirty.jsonl")

	// 严格核对每行真实 1-based 行号：
	// 第 1 行：带 UTF-8 BOM 的合法 messages（含 system/user/assistant/tool，允许空 content 字符串）
	// 第 2 行：空行
	// 第 3 行：坏 JSON
	// 第 4 行：仅空白行
	// 第 5 行：合法 messages
	// 第 6 行：messages 中 content 为数字
	// 第 7 行：messages 中 content 缺失
	// 第 8 行：messages 中 content 为 null
	// 第 9 行：混用 text schema
	// 第 10 行：非对象 JSON（数组）
	// 第 11 行：结尾空行
	lines := []string{
		"\xEF\xBB\xBF" + `{"messages":[{"role":"system","content":"你是助手"},{"role":"user","content":"查天气"},{"role":"assistant","content":""},{"role":"tool","content":"晴 25℃"}]}`,
		"",
		`{"messages":[{"role":"user","content":"broken"`,
		"   \t  ",
		`{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}]}`,
		`{"messages":[{"role":"user","content":123}]}`,
		`{"messages":[{"role":"user"}]}`,
		`{"messages":[{"role":"user","content":null}]}`,
		`{"text":"这里混用了 text 格式"}`,
		`["not","an","object"]`,
		"",
	}
	content := strings.Join(lines, "\r\n")
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatalf("write test jsonl: %v", err)
	}

	report, err := ValidateFile(p)
	if err != nil {
		t.Fatalf("ValidateFile returned unexpected error: %v", err)
	}

	if report.FormatType != FormatMessages {
		t.Fatalf("expected format %q, got %q", FormatMessages, report.FormatType)
	}
	if report.ValidLines != 2 {
		t.Fatalf("expected 2 valid lines (BOM line 1 and line 5), got %d (errors=%+v)", report.ValidLines, report.Errors)
	}
	if report.BlankLines != 2 {
		t.Fatalf("expected 2 blank lines (lines 2 and 4), got %d", report.BlankLines)
	}
	if report.TotalLines != 10 {
		t.Fatalf("expected 10 total lines, got %d", report.TotalLines)
	}
	if len(report.SampleRows) != 2 {
		t.Fatalf("expected 2 sample rows, got %d", len(report.SampleRows))
	}
	if strings.HasPrefix(report.SampleRows[0], "\xEF\xBB\xBF") {
		t.Fatalf("expected BOM stripped from sample row 0, got %q", report.SampleRows[0])
	}

	wantErrLines := []int{3, 6, 7, 8, 9, 10}
	if len(report.Errors) != len(wantErrLines) {
		t.Fatalf("expected %d errors at lines %v, got %d: %+v", len(wantErrLines), wantErrLines, len(report.Errors), report.Errors)
	}
	for i, wantLine := range wantErrLines {
		got := report.Errors[i]
		if got.Line != wantLine {
			t.Errorf("error[%d]: expected line %d, got %d (reason=%q raw=%q)", i, wantLine, got.Line, got.Reason, got.Raw)
		}
		if strings.TrimSpace(got.Reason) == "" || !containsHan(got.Reason) {
			t.Errorf("error[%d] line %d: expected clear Chinese reason, got %q", i, got.Line, got.Reason)
		}
	}

	if !strings.Contains(report.Errors[4].Reason, "混用") {
		t.Errorf("expected line 9 error reason to mention schema mixing, got %q", report.Errors[4].Reason)
	}
}

func TestValidateFile_TextAndPromptCompletionAndEdgeCases(t *testing.T) {
	dir := t.TempDir()

	t.Run("text schema", func(t *testing.T) {
		p := filepath.Join(dir, "text.jsonl")
		data := strings.Join([]string{
			`{"text":"第一条训练文本"}`,
			`{"text":"   "}`,
			`{"text":42}`,
			`{"text":null}`,
			`{"messages":[{"role":"user","content":"混入 messages"}]}`,
		}, "\n") + "\n"
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
		rep, err := ValidateFile(p)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.FormatType != FormatText || rep.ValidLines != 1 || len(rep.Errors) != 4 {
			t.Fatalf("unexpected text report: %+v", rep)
		}
		wantLines := []int{2, 3, 4, 5}
		for i, wl := range wantLines {
			if rep.Errors[i].Line != wl {
				t.Errorf("err[%d] expected line %d, got %d", i, wl, rep.Errors[i].Line)
			}
		}
	})

	t.Run("prompt_completion schema", func(t *testing.T) {
		p := filepath.Join(dir, "pc.jsonl")
		data := strings.Join([]string{
			`{"prompt":"问题1","completion":"回答1"}`,
			`{"prompt":"缺回答"}`,
			`{"completion":"缺问题"}`,
			`{"prompt":"问题","completion":99}`,
			`{"prompt":null,"completion":"x"}`,
			`{"prompt":"","completion":""}`,
		}, "\n")
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
		rep, err := ValidateFile(p)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.FormatType != FormatPromptCompletion || rep.ValidLines != 2 || len(rep.Errors) != 4 {
			t.Fatalf("unexpected prompt_completion report: %+v", rep)
		}
		wantLines := []int{2, 3, 4, 5}
		for i, wl := range wantLines {
			if rep.Errors[i].Line != wl {
				t.Errorf("err[%d] expected line %d, got %d", i, wl, rep.Errors[i].Line)
			}
		}
	})

	t.Run("invalid utf8 and empty messages and null object", func(t *testing.T) {
		p := filepath.Join(dir, "edge.jsonl")
		raw := "null\n" +
			`{"messages":[]}` + "\n" +
			`{"messages":[{"role":"  ","content":"空角色"}]}` + "\n" +
			"{\"text\":\"bad\xffbyte\"}\n" +
			`{"text":"ok","messages":[{"role":"user","content":"both"}]}` + "\n" +
			`{"foo":"bar"}` + "\n"
		if err := os.WriteFile(p, []byte(raw), 0o644); err != nil {
			t.Fatal(err)
		}
		rep, err := ValidateFile(p)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.ValidLines != 0 || len(rep.Errors) != 6 {
			t.Fatalf("expected 0 valid and 6 errors, got: %+v", rep)
		}
		for i := range rep.Errors {
			if rep.Errors[i].Line != i+1 {
				t.Errorf("err[%d] expected line %d, got %d", i, i+1, rep.Errors[i].Line)
			}
			if !containsHan(rep.Errors[i].Reason) {
				t.Errorf("err[%d] expected Chinese reason, got %q", i, rep.Errors[i].Reason)
			}
		}
	})

	t.Run("large line over 1MB supported", func(t *testing.T) {
		p := filepath.Join(dir, "large.jsonl")
		big := strings.Repeat("甲", 600*1024) // ~1.8 MB UTF-8
		data := `{"text":"` + big + `"}` + "\n"
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
		rep, err := ValidateFile(p)
		if err != nil {
			t.Fatalf("ValidateFile failed on >1MB line: %v", err)
		}
		if rep.ValidLines != 1 || len(rep.Errors) != 0 {
			t.Fatalf("expected 1 valid line with 0 errors, got %+v", rep)
		}
	})
}

func TestValidateFile_SampleRowsCappedAtFive(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "many.jsonl")
	var b strings.Builder
	for i := 0; i < 8; i++ {
		b.WriteString(`{"text":"row"}`)
		b.WriteByte('\n')
	}
	if err := os.WriteFile(p, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err := ValidateFile(p)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if rep.ValidLines != 8 {
		t.Fatalf("expected 8 valid lines, got %d", rep.ValidLines)
	}
	if len(rep.SampleRows) != 5 {
		t.Fatalf("expected 5 sample rows, got %d", len(rep.SampleRows))
	}
}

func TestValidateFile_AlpacaSchemaAndEdgeCases(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "alpaca.jsonl")
	lines := []string{
		`{"instruction":"你好","input":"","output":"<think>先想一下</think>\n你好！"}`,
		`{"instruction":"翻译为英文","input":"早上好","output":"Good morning"}`,
		`{"instruction":"写一首诗","output":"春风吹又生"}`,
		`{"system":"你是专业助手","instruction":"解释 Go","input":null,"output":"Go 是静态类型语言","meta":"extra"}`,
		`{"instruction":"缺 output"}`,
		`{"output":"缺 instruction"}`,
		`{"instruction":"   ","input":"","output":"空指令"}`,
		`{"instruction":"空输出","input":"","output":"  "}`,
		`{"instruction":"非法 input","input":123,"output":"ok"}`,
		`{"system":42,"instruction":"非法 system","output":"ok"}`,
		`{"instruction":"非法 output","output":null}`,
		`{"input":"只有 input"}`,
		`{"instruction":"混用","output":"ok","messages":[{"role":"user","content":"x"}]}`,
		`{"messages":[{"role":"user","content":"跨行混用"}]}`,
	}
	if err := os.WriteFile(p, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := ValidateFile(p)
	if err != nil {
		t.Fatalf("ValidateFile returned unexpected error: %v", err)
	}
	if rep.FormatType != FormatAlpaca {
		t.Fatalf("expected format %q, got %q", FormatAlpaca, rep.FormatType)
	}
	if rep.ValidLines != 4 {
		t.Fatalf("expected 4 valid alpaca lines, got %d (errors=%+v)", rep.ValidLines, rep.Errors)
	}
	wantErrLines := []int{5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
	if len(rep.Errors) != len(wantErrLines) {
		t.Fatalf("expected %d errors at lines %v, got %d: %+v", len(wantErrLines), wantErrLines, len(rep.Errors), rep.Errors)
	}
	for i, wl := range wantErrLines {
		got := rep.Errors[i]
		if got.Line != wl {
			t.Errorf("err[%d]: expected line %d, got %d (reason=%q)", i, wl, got.Line, got.Reason)
		}
		if !containsHan(got.Reason) {
			t.Errorf("err[%d] line %d: expected Chinese reason, got %q", i, wl, got.Reason)
		}
	}
	if !strings.Contains(rep.Errors[8].Reason, "混用") {
		t.Errorf("expected line 13 reason to mention 混用, got %q", rep.Errors[8].Reason)
	}
	if !strings.Contains(rep.Errors[9].Reason, "混用") {
		t.Errorf("expected line 14 reason to mention 混用, got %q", rep.Errors[9].Reason)
	}
}
