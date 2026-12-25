package kb

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestSplitText_EmptyAndWhitespace(t *testing.T) {
	cases := []struct {
		name string
		in   string
	}{
		{"empty", ""},
		{"spaces", "   \t  "},
		{"newlines", "\r\n\n\r\n"},
		{"bom_only", "\ufeff   \n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := SplitText(tc.in, 500, 80)
			if len(got) != 0 {
				t.Fatalf("expected empty slice for %q, got %#v", tc.in, got)
			}
		})
	}
}

func TestSplitText_SingleCharAndBOM(t *testing.T) {
	got := SplitText("\ufeff中", 500, 80)
	if len(got) != 1 || got[0] != "中" {
		t.Fatalf("expected [\"中\"], got %#v", got)
	}
	got = SplitText("\ufeff第一行\r\n\r\n第二行", 500, 80)
	if len(got) != 1 || strings.ContainsRune(got[0], '\ufeff') || strings.ContainsRune(got[0], '\r') {
		t.Fatalf("expected BOM and CR stripped, got %#v", got)
	}
	if !strings.Contains(got[0], "第一行") || !strings.Contains(got[0], "第二行") {
		t.Fatalf("missing paragraphs in %#v", got)
	}
}

func TestSplitText_MixedChineseEnglishParagraphs(t *testing.T) {
	text := "第一段讲述退货政策。支持七天无理由退货。\n\n" +
		"Second paragraph describes warranty coverage. Standard warranty lasts 12 months! Please keep your receipt.\n\n" +
		"第三段说明联系客服方式；工作时间为每日九点至二十一点？如有疑问请发邮件。"

	chunks := SplitText(text, 60, 12)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks, got %d: %#v", len(chunks), chunks)
	}
	for i, c := range chunks {
		if !utf8.ValidString(c) {
			t.Fatalf("chunk %d is invalid UTF-8: %q", i, c)
		}
		if strings.TrimSpace(c) == "" {
			t.Fatalf("chunk %d is empty/whitespace", i)
		}
		if utf8.RuneCountInString(c) > 60 {
			t.Fatalf("chunk %d exceeds chunkSize 60 (got %d runes): %q", i, utf8.RuneCountInString(c), c)
		}
	}
	joined := strings.Join(chunks, "\n")
	for _, needle := range []string{"退货政策", "warranty coverage", "联系客服方式"} {
		if !strings.Contains(joined, needle) {
			t.Fatalf("expected %q to appear in chunks: %#v", needle, chunks)
		}
	}
}

func TestSplitText_SentenceSplittingNoNewlines(t *testing.T) {
	text := "苹果公司发布新款芯片。性能相比上一代提升明显！功耗控制也非常优秀？开发者可以轻松迁移已有应用；社区生态持续繁荣。"
	chunks := SplitText(text, 24, 6)
	if len(chunks) < 3 {
		t.Fatalf("expected >= 3 chunks, got %d: %#v", len(chunks), chunks)
	}
	for i, c := range chunks {
		if !utf8.ValidString(c) {
			t.Fatalf("chunk %d invalid UTF-8", i)
		}
		if utf8.RuneCountInString(c) > 24 {
			t.Fatalf("chunk %d exceeds max rune len 24: %q", i, c)
		}
	}
	// 至少一个块应以中文句号/感叹/问号/分号结尾，体现优先沿句界切分。
	hasBoundary := false
	for _, c := range chunks[:len(chunks)-1] {
		if strings.HasSuffix(c, "。") || strings.HasSuffix(c, "！") || strings.HasSuffix(c, "？") || strings.HasSuffix(c, "；") {
			hasBoundary = true
			break
		}
	}
	if !hasBoundary {
		t.Fatalf("expected sentence boundary splitting, got %#v", chunks)
	}
}

func TestSplitText_OverlapPreserved(t *testing.T) {
	// 构造无标点长中文序列，验证滑窗重叠且不会截断多字节字符。
	text := strings.Repeat("甲乙丙丁戊己庚辛壬癸", 8) // 80 个汉字
	chunks := SplitText(text, 30, 10)
	if len(chunks) < 3 {
		t.Fatalf("expected >= 3 chunks, got %d: %#v", len(chunks), chunks)
	}
	for i := 0; i < len(chunks)-1; i++ {
		tail := []rune(chunks[i])
		if len(tail) < 10 {
			continue
		}
		expectedOverlap := string(tail[len(tail)-10:])
		if !strings.HasPrefix(chunks[i+1], expectedOverlap) {
			t.Fatalf("chunk %d should start with overlap %q from chunk %d (%q), got %q", i+1, expectedOverlap, i, chunks[i], chunks[i+1])
		}
	}
}

func TestSplitText_ParagraphOverlapPreserved(t *testing.T) {
	// 段落切分后，后续块应包含前一块尾部的重叠片段。
	p1 := "一二三四五六七八九十甲乙丙丁戊己"
	p2 := "子丑寅卯辰巳午未申酉戌亥天地玄黄"
	text := p1 + "\n\n" + p2
	chunks := SplitText(text, 20, 6)
	if len(chunks) < 2 {
		t.Fatalf("expected >= 2 chunks, got %d: %#v", len(chunks), chunks)
	}
	r1 := []rune(chunks[0])
	overlap := string(r1[len(r1)-6:])
	if !strings.Contains(chunks[1], overlap) {
		t.Fatalf("expected chunk[1] %q to contain overlap %q from chunk[0] %q", chunks[1], overlap, chunks[0])
	}
}

func TestSplitText_OverlapGuardAndDefaults(t *testing.T) {
	// overlap >= chunkSize 不得死循环，且应正常切分。
	text := strings.Repeat("测试文档内容", 15) // 90 个汉字
	chunks := SplitText(text, 10, 10)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks with overlap==size, got %#v", chunks)
	}
	for _, c := range chunks {
		if utf8.RuneCountInString(c) > 10 || !utf8.ValidString(c) {
			t.Fatalf("invalid chunk %q", c)
		}
	}

	chunks = SplitText(text, 1, 5)
	if len(chunks) != utf8.RuneCountInString(text) {
		t.Fatalf("expected 1-rune chunks count %d, got %d", utf8.RuneCountInString(text), len(chunks))
	}

	// <= 0 参数走默认 500/80。
	longText := strings.Repeat("默", 650)
	defChunks := SplitText(longText, 0, -5)
	if len(defChunks) != 2 {
		t.Fatalf("expected 2 chunks with default 500/80, got %d", len(defChunks))
	}
	if utf8.RuneCountInString(defChunks[0]) != 500 {
		t.Fatalf("expected first default chunk length 500, got %d", utf8.RuneCountInString(defChunks[0]))
	}
	if utf8.RuneCountInString(defChunks[1]) != 230 {
		// 650 - (500 - 80) = 230
		t.Fatalf("expected second default chunk length 230, got %d", utf8.RuneCountInString(defChunks[1]))
	}
}

func TestSplitText_NeverSplitsMultibyteRunes(t *testing.T) {
	text := strings.Repeat("🚀中文测试🙂", 30)
	chunks := SplitText(text, 13, 4)
	if len(chunks) < 5 {
		t.Fatalf("expected many chunks, got %d", len(chunks))
	}
	for i, c := range chunks {
		if !utf8.ValidString(c) {
			t.Fatalf("chunk %d contains corrupted UTF-8 bytes: %x", i, []byte(c))
		}
		if utf8.RuneCountInString(c) > 13 {
			t.Fatalf("chunk %d exceeds 13 runes: %d", i, utf8.RuneCountInString(c))
		}
	}
}
