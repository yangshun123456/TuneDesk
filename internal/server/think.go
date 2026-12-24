package server

import (
	"regexp"
	"strings"
)

var reThinkTag = regexp.MustCompile(`(?i)</?think>`)

// SplitThinking 拆分 <think>...</think> 推理链内容与最终正文。
// 兼容无标签文本、流式未闭合 <think> 块、多段 <think> 块，以及模板预填开标签导致的孤立 </think>。
func SplitThinking(raw string) (reasoning, content string) {
	if raw == "" {
		return "", ""
	}

	locs := reThinkTag.FindAllStringIndex(raw, -1)
	if len(locs) == 0 {
		return "", strings.TrimSpace(raw)
	}

	var (
		reasonParts  []string
		contentParts []string
		pos          int
		inThink      bool
	)

	for i, loc := range locs {
		seg := raw[pos:loc[0]]
		tag := strings.ToLower(raw[loc[0]:loc[1]])

		if tag == "<think>" {
			if inThink {
				if trimmed := strings.TrimSpace(seg); trimmed != "" {
					reasonParts = append(reasonParts, trimmed)
				}
			} else {
				if seg != "" {
					contentParts = append(contentParts, seg)
				}
				inThink = true
			}
		} else {
			// 若首个标签就是 </think>，说明聊天模板已在 prompt 中预填了 <think>，其前置文本属于推理链。
			if inThink || i == 0 {
				if trimmed := strings.TrimSpace(seg); trimmed != "" {
					reasonParts = append(reasonParts, trimmed)
				}
				inThink = false
			} else if seg != "" {
				contentParts = append(contentParts, seg)
			}
		}

		pos = loc[1]
	}

	tail := raw[pos:]
	if inThink {
		if trimmed := strings.TrimSpace(tail); trimmed != "" {
			reasonParts = append(reasonParts, trimmed)
		}
	} else if tail != "" {
		contentParts = append(contentParts, tail)
	}

	return strings.TrimSpace(strings.Join(reasonParts, "\n\n")), strings.TrimSpace(strings.Join(contentParts, ""))
}
