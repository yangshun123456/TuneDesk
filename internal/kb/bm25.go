package kb

import (
	"math"
	"sort"
	"strings"
	"unicode"
)

const (
	bm25K1 = 1.5
	bm25B  = 0.75
)

// ScoredChunk 表示参与 BM25 评分的文档切片。
type ScoredChunk struct {
	ID      string
	Content string
}

// RankItem 表示单路检索（BM25 或向量余弦）的命中项及其得分。
type RankItem struct {
	ID    string
	Score float64
}

// Tokenize 对中英文混合文本分词：
// 英文与数字转小写按词切分（[a-z0-9]+），连续汉字生成 unigram 与相邻 bigram，
// 兼顾单字查询与多字短语精准命中。
func Tokenize(text string) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}

	var tokens []string
	var asciiBuf []rune
	var hanBuf []rune

	flushASCII := func() {
		if len(asciiBuf) > 0 {
			tokens = append(tokens, string(asciiBuf))
			asciiBuf = asciiBuf[:0]
		}
	}
	flushHan := func() {
		if len(hanBuf) == 0 {
			return
		}
		for i := range hanBuf {
			tokens = append(tokens, string(hanBuf[i:i+1]))
		}
		for i := 0; i+1 < len(hanBuf); i++ {
			tokens = append(tokens, string(hanBuf[i:i+2]))
		}
		hanBuf = hanBuf[:0]
	}

	for _, r := range strings.ToLower(text) {
		switch {
		case isASCIIAlnum(r):
			flushHan()
			asciiBuf = append(asciiBuf, r)
		case unicode.Is(unicode.Han, r):
			flushASCII()
			hanBuf = append(hanBuf, r)
		default:
			flushASCII()
			flushHan()
		}
	}
	flushASCII()
	flushHan()
	return tokens
}

func isASCIIAlnum(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')
}

// BM25Search 使用 Okapi BM25（k1=1.5, b=0.75，Lucene 平滑 IDF）对切片评分排序，
// 仅返回得分 > 0 的结果；topK <= 0 时返回全部正分命中。
func BM25Search(docs []ScoredChunk, query string, topK int) []RankItem {
	if len(docs) == 0 {
		return nil
	}
	queryTokens := Tokenize(query)
	if len(queryTokens) == 0 {
		return nil
	}

	// 查询词去重，避免重复词放大权重；多字中文短语已通过 bigram 自然加权。
	seenQuery := make(map[string]struct{}, len(queryTokens))
	uniqueQuery := make([]string, 0, len(queryTokens))
	for _, qt := range queryTokens {
		if _, ok := seenQuery[qt]; ok {
			continue
		}
		seenQuery[qt] = struct{}{}
		uniqueQuery = append(uniqueQuery, qt)
	}

	nDocs := len(docs)
	docTFs := make([]map[string]int, nDocs)
	docLens := make([]int, nDocs)
	df := make(map[string]int, len(uniqueQuery))
	totalLen := 0

	for i, d := range docs {
		toks := Tokenize(d.Content)
		docLens[i] = len(toks)
		totalLen += len(toks)
		tf := make(map[string]int, len(toks))
		for _, tok := range toks {
			tf[tok]++
		}
		docTFs[i] = tf
		for _, qt := range uniqueQuery {
			if tf[qt] > 0 {
				df[qt]++
			}
		}
	}

	if totalLen == 0 {
		return nil
	}
	avgDL := float64(totalLen) / float64(nDocs)

	idf := make(map[string]float64, len(uniqueQuery))
	for _, qt := range uniqueQuery {
		freq := df[qt]
		if freq == 0 {
			continue
		}
		// 采用 Lucene BM25 平滑 IDF，避免小语料库（如单文档或全命中词）出现 IDF <= 0。
		idf[qt] = math.Log(1.0 + (float64(nDocs)-float64(freq)+0.5)/(float64(freq)+0.5))
	}
	if len(idf) == 0 {
		return nil
	}

	var results []RankItem
	for i, d := range docs {
		if docLens[i] == 0 {
			continue
		}
		tf := docTFs[i]
		dlNorm := bm25K1 * (1.0 - bm25B + bm25B*(float64(docLens[i])/avgDL))
		score := 0.0
		for _, qt := range uniqueQuery {
			w, ok := idf[qt]
			if !ok {
				continue
			}
			f := float64(tf[qt])
			if f <= 0 {
				continue
			}
			score += w * (f * (bm25K1 + 1.0)) / (f + dlNorm)
		}
		if score > 0 {
			results = append(results, RankItem{ID: d.ID, Score: score})
		}
	}

	sort.Slice(results, func(i, j int) bool {
		if results[i].Score != results[j].Score {
			return results[i].Score > results[j].Score
		}
		return results[i].ID < results[j].ID
	})

	if topK > 0 && len(results) > topK {
		results = results[:topK]
	}
	return results
}
