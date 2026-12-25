package kb

import (
	"encoding/binary"
	"math"
	"sort"
)

// DefaultRRFK 是倒数排名融合（RRF）的默认平滑常数。
const DefaultRRFK = 60

// FusedItem 表示 RRF 融合后的候选条目（排名从 1 开始，0 表示未出现在该路）。
type FusedItem struct {
	ID       string
	Score    float64
	BM25Rank int
	VecRank  int
}

// EncodeVector 将 float32 向量编码为小端字节数组（BLOB）。
func EncodeVector(vec []float32) []byte {
	if len(vec) == 0 {
		return nil
	}
	buf := make([]byte, len(vec)*4)
	for i, v := range vec {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

// DecodeVector 将小端字节数组解码为 float32 向量。
// 空数据、字节长度非 4 的倍数、维度不匹配或包含 NaN/Inf 时返回 false。
func DecodeVector(raw []byte, expectedDim int) ([]float32, bool) {
	if len(raw) == 0 || len(raw)%4 != 0 {
		return nil, false
	}
	dim := len(raw) / 4
	if expectedDim > 0 && dim != expectedDim {
		return nil, false
	}
	vec := make([]float32, dim)
	for i := 0; i < dim; i++ {
		v := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, false
		}
		vec[i] = v
	}
	return vec, true
}

// CosineSimilarity 计算两个等长向量的余弦相似度；异常输入（维度不一致、零向量、NaN/Inf）返回 0。
func CosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		x := float64(a[i])
		y := float64(b[i])
		if math.IsNaN(x) || math.IsInf(x, 0) || math.IsNaN(y) || math.IsInf(y, 0) {
			return 0
		}
		dot += x * y
		normA += x * x
		normB += y * y
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	sim := dot / (math.Sqrt(normA) * math.Sqrt(normB))
	if math.IsNaN(sim) || math.IsInf(sim, 0) {
		return 0
	}
	return sim
}

// RRFFuse 使用 Reciprocal Rank Fusion 合并 BM25 与向量两路排名（1-based），
// 按融合得分降序及确定性规则排序。k <= 0 时默认使用 60。
func RRFFuse(bm25Ranks, vecRanks []RankItem, k int, topK int) []FusedItem {
	if k <= 0 {
		k = DefaultRRFK
	}

	items := make(map[string]*FusedItem, len(bm25Ranks)+len(vecRanks))
	addRank := func(list []RankItem, isBM25 bool) {
		seen := make(map[string]struct{}, len(list))
		rank := 0
		for _, item := range list {
			if _, dup := seen[item.ID]; dup {
				continue
			}
			seen[item.ID] = struct{}{}
			rank++
			entry, ok := items[item.ID]
			if !ok {
				entry = &FusedItem{ID: item.ID}
				items[item.ID] = entry
			}
			entry.Score += 1.0 / float64(k+rank)
			if isBM25 {
				entry.BM25Rank = rank
			} else {
				entry.VecRank = rank
			}
		}
	}

	addRank(bm25Ranks, true)
	addRank(vecRanks, false)

	if len(items) == 0 {
		return nil
	}

	out := make([]FusedItem, 0, len(items))
	for _, entry := range items {
		out = append(out, *entry)
	}

	sort.Slice(out, func(i, j int) bool {
		if math.Abs(out[i].Score-out[j].Score) > 1e-12 {
			return out[i].Score > out[j].Score
		}
		bestI := bestPositiveRank(out[i].BM25Rank, out[i].VecRank)
		bestJ := bestPositiveRank(out[j].BM25Rank, out[j].VecRank)
		if bestI != bestJ {
			return bestI < bestJ
		}
		if out[i].BM25Rank != out[j].BM25Rank {
			if out[i].BM25Rank == 0 {
				return false
			}
			if out[j].BM25Rank == 0 {
				return true
			}
			return out[i].BM25Rank < out[j].BM25Rank
		}
		return out[i].ID < out[j].ID
	})

	if topK > 0 && len(out) > topK {
		out = out[:topK]
	}
	return out
}

func bestPositiveRank(a, b int) int {
	switch {
	case a > 0 && b > 0:
		if a < b {
			return a
		}
		return b
	case a > 0:
		return a
	case b > 0:
		return b
	default:
		return math.MaxInt
	}
}
