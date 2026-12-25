package kb

import (
	"slices"
	"testing"
)

func TestTokenize_ChineseAndEnglish(t *testing.T) {
	tokens := Tokenize("MLX 工作台：退货规则 v2.1！")
	for _, want := range []string{"mlx", "v2", "1", "工", "作", "台", "工作", "作台", "退", "货", "规", "则", "退货", "货规", "规则"} {
		if !slices.Contains(tokens, want) {
			t.Fatalf("expected token %q in %#v", want, tokens)
		}
	}
	// 单字中文应生成 unigram 且不报错。
	single := Tokenize("猫")
	if len(single) != 1 || single[0] != "猫" {
		t.Fatalf("expected [\"猫\"], got %#v", single)
	}
}

func TestBM25Search_ChineseBigramRanking(t *testing.T) {
	docs := []ScoredChunk{
		{ID: "scattered", Content: "退回邮费需要自己承担，货物签收前请核对，规划发货时间，原则上不加急。"},
		{ID: "exact", Content: "本店退货规则说明：签收后七天内支持无理由退货规则办理。"},
		{ID: "unrelated", Content: "Apple Silicon M4 Pro supports unified memory inference."},
	}

	got := BM25Search(docs, "退货规则", 5)
	if len(got) != 2 {
		t.Fatalf("expected 2 matching docs, got %#v", got)
	}
	if got[0].ID != "exact" {
		t.Fatalf("expected exact bigram match first, got %#v", got)
	}
	if got[0].Score <= got[1].Score {
		t.Fatalf("expected exact score > scattered score, got %#v", got)
	}
}

func TestBM25Search_SingleCharChineseQuery(t *testing.T) {
	docs := []ScoredChunk{
		{ID: "d1", Content: "家里有一只橘猫非常喜欢晒太阳。"},
		{ID: "d2", Content: "今天天气晴朗，适合出门散步。"},
	}
	got := BM25Search(docs, "猫", 5)
	if len(got) != 1 || got[0].ID != "d1" || got[0].Score <= 0 {
		t.Fatalf("expected d1 positive match for single char query, got %#v", got)
	}
}

func TestBM25Search_EnglishCaseInsensitiveAndSmallCorpus(t *testing.T) {
	docs := []ScoredChunk{
		{ID: "d1", Content: "FastEmbed runs ONNX Runtime on CPUExecutionProvider."},
		{ID: "d2", Content: "ONNX models are lightweight and fast."},
	}
	// 即使所有文档都包含 onnx，也应返回正分结果（使用 Lucene 平滑 IDF）。
	got := BM25Search(docs, "ONNX", 5)
	if len(got) != 2 {
		t.Fatalf("expected both docs matching ONNX, got %#v", got)
	}
	if got[0].Score <= 0 || got[1].Score <= 0 {
		t.Fatalf("expected positive scores, got %#v", got)
	}

	got = BM25Search(docs, "cpuexecutionprovider", 1)
	if len(got) != 1 || got[0].ID != "d1" {
		t.Fatalf("expected d1 for lowercase query, got %#v", got)
	}
}

func TestBM25Search_EmptyAndNonMatching(t *testing.T) {
	docs := []ScoredChunk{
		{ID: "d1", Content: "知识库测试内容"},
	}
	if got := BM25Search(docs, "", 5); len(got) != 0 {
		t.Fatalf("expected empty for empty query, got %#v", got)
	}
	if got := BM25Search(docs, "   ！！！  ", 5); len(got) != 0 {
		t.Fatalf("expected empty for punctuation-only query, got %#v", got)
	}
	if got := BM25Search(docs, "火星移民计划", 5); len(got) != 0 {
		t.Fatalf("expected empty for non-matching query, got %#v", got)
	}
	if got := BM25Search(nil, "测试", 5); len(got) != 0 {
		t.Fatalf("expected empty for nil docs, got %#v", got)
	}
}
