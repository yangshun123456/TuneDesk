package server

import "testing"

func TestSplitThinking(t *testing.T) {
	cases := []struct {
		name          string
		raw           string
		wantReasoning string
		wantContent   string
	}{
		{
			name:          "complete_block",
			raw:           "<think>先分析问题</think>最终答案",
			wantReasoning: "先分析问题",
			wantContent:   "最终答案",
		},
		{
			name:          "complete_block_with_newlines",
			raw:           "<think>\n步骤1\n步骤2\n</think>\n\n结果如下",
			wantReasoning: "步骤1\n步骤2",
			wantContent:   "结果如下",
		},
		{
			name:          "no_think_tags",
			raw:           "普通回答内容",
			wantReasoning: "",
			wantContent:   "普通回答内容",
		},
		{
			name:          "unclosed_streaming_think",
			raw:           "<think>思路一半",
			wantReasoning: "思路一半",
			wantContent:   "",
		},
		{
			name:          "orphan_closing_tag",
			raw:           "模板预填了开标签后的思路</think>正式回答",
			wantReasoning: "模板预填了开标签后的思路",
			wantContent:   "正式回答",
		},
		{
			name:          "empty_think_block",
			raw:           "<think></think>只有答案",
			wantReasoning: "",
			wantContent:   "只有答案",
		},
		{
			name:          "case_insensitive",
			raw:           "<THINK>思考过程</THINK>结论",
			wantReasoning: "思考过程",
			wantContent:   "结论",
		},
		{
			name:          "multiple_blocks",
			raw:           "<think>第一段</think>正文A<think>第二段</think>正文B",
			wantReasoning: "第一段\n\n第二段",
			wantContent:   "正文A正文B",
		},
		{
			name:          "empty_input",
			raw:           "",
			wantReasoning: "",
			wantContent:   "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotR, gotC := SplitThinking(tc.raw)
			if gotR != tc.wantReasoning || gotC != tc.wantContent {
				t.Fatalf("SplitThinking(%q) = (%q, %q), want (%q, %q)",
					tc.raw, gotR, gotC, tc.wantReasoning, tc.wantContent)
			}
		})
	}
}
