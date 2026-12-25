package kb

import (
	"math"
	"testing"
)

func TestEncodeDecodeVector_RoundTripAndRejects(t *testing.T) {
	orig := []float32{0.25, -0.5, 1.0, 0.0}
	raw := EncodeVector(orig)
	if len(raw) != len(orig)*4 {
		t.Fatalf("expected %d bytes, got %d", len(orig)*4, len(raw))
	}

	decoded, ok := DecodeVector(raw, 4)
	if !ok {
		t.Fatal("expected valid decode")
	}
	for i := range orig {
		if decoded[i] != orig[i] {
			t.Fatalf("index %d mismatch: want %f got %f", i, orig[i], decoded[i])
		}
	}

	// 空 BLOB
	if _, ok := DecodeVector(nil, 0); ok {
		t.Fatal("expected empty BLOB rejected")
	}
	// 非 4 的倍数
	if _, ok := DecodeVector([]byte{1, 2, 3}, 0); ok {
		t.Fatal("expected misaligned BLOB rejected")
	}
	// 维度不匹配
	if _, ok := DecodeVector(raw, 8); ok {
		t.Fatal("expected mismatched dim rejected")
	}
	// NaN / +Inf / -Inf 拒绝
	for _, badVal := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		badRaw := EncodeVector([]float32{1.0, badVal})
		if _, ok := DecodeVector(badRaw, 2); ok {
			t.Fatalf("expected non-finite value %v rejected", badVal)
		}
	}
}

func TestCosineSimilarity(t *testing.T) {
	if got := CosineSimilarity([]float32{1, 2, 3}, []float32{1, 2, 3}); math.Abs(got-1.0) > 1e-6 {
		t.Fatalf("expected 1.0 for identical vectors, got %f", got)
	}
	if got := CosineSimilarity([]float32{1, 0}, []float32{0, 1}); math.Abs(got) > 1e-6 {
		t.Fatalf("expected 0.0 for orthogonal vectors, got %f", got)
	}
	if got := CosineSimilarity([]float32{1, 0}, []float32{-1, 0}); math.Abs(got+1.0) > 1e-6 {
		t.Fatalf("expected -1.0 for opposite vectors, got %f", got)
	}
	// 异常情况返回 0
	if got := CosineSimilarity([]float32{1, 2}, []float32{1}); got != 0 {
		t.Fatalf("expected 0 for dim mismatch, got %f", got)
	}
	if got := CosineSimilarity([]float32{0, 0}, []float32{1, 1}); got != 0 {
		t.Fatalf("expected 0 for zero norm, got %f", got)
	}
	if got := CosineSimilarity([]float32{float32(math.NaN()), 1}, []float32{1, 1}); got != 0 {
		t.Fatalf("expected 0 for NaN input, got %f", got)
	}
}

func TestRRFFuse_RankBoostAndDeterministicTieBreak(t *testing.T) {
	bm25 := []RankItem{
		{ID: "a", Score: 10},
		{ID: "b", Score: 8},
		{ID: "c", Score: 5},
	}
	vec := []RankItem{
		{ID: "d", Score: 0.9},
		{ID: "b", Score: 0.85},
	}
	fused := RRFFuse(bm25, vec, 60, 4)
	if len(fused) != 4 {
		t.Fatalf("expected 4 items, got %#v", fused)
	}
	// "b" 在两路均排名第 2，融合得分最高：2 / (60+2) ≈ 0.032258
	if fused[0].ID != "b" {
		t.Fatalf("expected dual-hit 'b' ranked first, got %#v", fused)
	}
	wantB := 2.0 / 62.0
	if math.Abs(fused[0].Score-wantB) > 1e-9 {
		t.Fatalf("expected score %f for 'b', got %f", wantB, fused[0].Score)
	}
	// "a" 和 "d" 均单路第 1，得分相同，应按稳定规则排序（均在 'b' 之后、'c' 之前）。
	if fused[1].ID != "a" || fused[2].ID != "d" || fused[3].ID != "c" {
		t.Fatalf("unexpected deterministic order: %#v", fused)
	}
	// k <= 0 默认 60。
	defFused := RRFFuse(bm25, vec, 0, 1)
	if len(defFused) != 1 || math.Abs(defFused[0].Score-wantB) > 1e-9 {
		t.Fatalf("expected default k=60, got %#v", defFused)
	}
}
