package kb

import (
	"strings"
	"unicode/utf8"
)

const (
	// DefaultChunkSize 是知识库文档切块的默认目标长度（按 Unicode 字符数计）。
	DefaultChunkSize = 500
	// DefaultChunkOverlap 是相邻切块的默认重叠长度（按 Unicode 字符数计）。
	DefaultChunkOverlap = 80
)

type chunkSeparator struct {
	sep        string
	keepSuffix bool
	joiner     string
}

var chunkSeparators = []chunkSeparator{
	{sep: "\n\n", keepSuffix: false, joiner: "\n\n"},
	{sep: "\n", keepSuffix: false, joiner: "\n"},
	{sep: "。", keepSuffix: true, joiner: ""},
	{sep: "！", keepSuffix: true, joiner: ""},
	{sep: "？", keepSuffix: true, joiner: ""},
	{sep: "；", keepSuffix: true, joiner: ""},
	{sep: ". ", keepSuffix: true, joiner: " "},
	{sep: "! ", keepSuffix: true, joiner: " "},
	{sep: "? ", keepSuffix: true, joiner: " "},
	{sep: "; ", keepSuffix: true, joiner: " "},
}

type textAtom struct {
	text       string
	joiner     string
	fromWindow bool
}

// NormalizeChunkParams 校验并规整切片长度与重叠参数，防止 chunkOverlap >= chunkSize 导致死循环。
func NormalizeChunkParams(chunkSize, chunkOverlap int) (int, int) {
	if chunkSize <= 0 {
		chunkSize = DefaultChunkSize
	}
	if chunkOverlap <= 0 {
		chunkOverlap = DefaultChunkOverlap
	}
	if chunkOverlap >= chunkSize {
		chunkOverlap = chunkSize / 4
	}
	return chunkSize, chunkOverlap
}

// SplitText 按“段落 → 换行 → 中英文句界 → 字符滑窗”递归切分文本，
// 全程以 Unicode rune 为单位操作，避免截断多字节中文或表情字符。
func SplitText(text string, chunkSize, chunkOverlap int) []string {
	chunkSize, chunkOverlap = NormalizeChunkParams(chunkSize, chunkOverlap)

	cleaned := strings.TrimPrefix(text, "\ufeff")
	cleaned = strings.ReplaceAll(cleaned, "\r\n", "\n")
	cleaned = strings.ReplaceAll(cleaned, "\r", "\n")
	cleaned = strings.TrimSpace(cleaned)
	if cleaned == "" {
		return nil
	}

	if utf8.RuneCountInString(cleaned) <= chunkSize {
		return []string{cleaned}
	}

	atoms := splitToAtoms(cleaned, 0, chunkSize, chunkOverlap, "")
	return packAtoms(atoms, chunkSize, chunkOverlap)
}

func splitToAtoms(text string, level, chunkSize, chunkOverlap int, joiner string) []textAtom {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return nil
	}
	if utf8.RuneCountInString(trimmed) <= chunkSize {
		return []textAtom{{text: trimmed, joiner: joiner}}
	}
	if level >= len(chunkSeparators) {
		windows := splitByRuneWindow(trimmed, chunkSize, chunkOverlap)
		out := make([]textAtom, 0, len(windows))
		for _, w := range windows {
			out = append(out, textAtom{text: w, fromWindow: true})
		}
		return out
	}

	rule := chunkSeparators[level]
	pieces := splitKeepingSeparator(trimmed, rule)
	if len(pieces) < 2 {
		return splitToAtoms(trimmed, level+1, chunkSize, chunkOverlap, joiner)
	}

	var out []textAtom
	for i, piece := range pieces {
		pieceJoiner := rule.joiner
		if i == 0 {
			pieceJoiner = joiner
		}
		if utf8.RuneCountInString(piece) <= chunkSize {
			out = append(out, textAtom{text: piece, joiner: pieceJoiner})
			continue
		}
		sub := splitToAtoms(piece, level+1, chunkSize, chunkOverlap, pieceJoiner)
		out = append(out, sub...)
	}
	return out
}

func splitKeepingSeparator(text string, rule chunkSeparator) []string {
	parts := strings.Split(text, rule.sep)
	if len(parts) < 2 {
		return nil
	}
	out := make([]string, 0, len(parts))
	for i, part := range parts {
		candidate := part
		if rule.keepSuffix && i < len(parts)-1 {
			candidate = part + strings.TrimRight(rule.sep, " ")
		}
		candidate = strings.TrimSpace(candidate)
		if candidate != "" {
			out = append(out, candidate)
		}
	}
	return out
}

func splitByRuneWindow(text string, chunkSize, chunkOverlap int) []string {
	runes := []rune(text)
	if len(runes) == 0 {
		return nil
	}
	step := chunkSize - chunkOverlap
	if step < 1 {
		step = 1
	}

	var chunks []string
	for start := 0; start < len(runes); start += step {
		end := start + chunkSize
		if end >= len(runes) {
			piece := strings.TrimSpace(string(runes[start:]))
			if piece != "" {
				chunks = append(chunks, piece)
			}
			break
		}
		piece := strings.TrimSpace(string(runes[start:end]))
		if piece != "" {
			chunks = append(chunks, piece)
		}
	}
	return chunks
}

func packAtoms(atoms []textAtom, chunkSize, chunkOverlap int) []string {
	if len(atoms) == 0 {
		return nil
	}

	var chunks []string
	cur := ""
	curLen := 0

	flush := func() {
		trimmed := strings.TrimSpace(cur)
		if trimmed != "" {
			chunks = append(chunks, trimmed)
		}
		cur = ""
		curLen = 0
	}

	for _, atom := range atoms {
		if atom.fromWindow {
			if curLen > 0 {
				flush()
			}
			chunks = append(chunks, atom.text)
			continue
		}

		atomLen := utf8.RuneCountInString(atom.text)
		if curLen == 0 {
			cur = atom.text
			curLen = atomLen
			continue
		}

		sep := atom.joiner
		sepLen := utf8.RuneCountInString(sep)
		if curLen+sepLen+atomLen <= chunkSize {
			cur += sep + atom.text
			curLen += sepLen + atomLen
			continue
		}

		prev := strings.TrimSpace(cur)
		if prev != "" {
			chunks = append(chunks, prev)
		}

		overlap := tailRunes(prev, chunkOverlap)
		if overlap == "" {
			cur = atom.text
			curLen = atomLen
			continue
		}

		ovJoiner := ""
		if sep == "\n\n" || sep == "\n" {
			ovJoiner = "\n"
		} else if sep == " " {
			ovJoiner = " "
		}
		combined := overlap + ovJoiner + atom.text
		combinedLen := utf8.RuneCountInString(combined)
		if combinedLen <= chunkSize {
			cur = combined
			curLen = combinedLen
			continue
		}

		// 若重叠前缀加上新片段超出 chunkSize，对合并文本做滑窗切分以同时满足长度上限与重叠要求。
		windows := splitByRuneWindow(combined, chunkSize, chunkOverlap)
		if len(windows) > 1 {
			chunks = append(chunks, windows[:len(windows)-1]...)
			last := windows[len(windows)-1]
			cur = last
			curLen = utf8.RuneCountInString(last)
		} else if len(windows) == 1 {
			cur = windows[0]
			curLen = utf8.RuneCountInString(windows[0])
		} else {
			cur = atom.text
			curLen = atomLen
		}
	}

	if curLen > 0 {
		flush()
	}
	return chunks
}

func tailRunes(s string, n int) string {
	if n <= 0 || s == "" {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}
	return string(runes[len(runes)-n:])
}
