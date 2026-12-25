package kb

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
)

func newTestKBService(t *testing.T) (*Service, *db.DB, config.Paths) {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs: %v", err)
	}
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })
	settings := config.NewStore(paths)
	svc := NewService(paths, settings, database, nil)
	return svc, database, paths
}

func TestService_BaseCRUDAndCascadeDelete(t *testing.T) {
	svc, database, _ := newTestKBService(t)

	// 空名称拒绝。
	if _, err := svc.CreateBase("   ", "desc", 0, 0); err == nil {
		t.Fatal("expected error for empty name")
	}

	b, err := svc.CreateBase("产品手册", "售后与保修", 0, 0)
	if err != nil {
		t.Fatalf("CreateBase: %v", err)
	}
	if b.ChunkSize != DefaultChunkSize || b.ChunkOverlap != DefaultChunkOverlap {
		t.Fatalf("expected default chunk params 500/80, got %d/%d", b.ChunkSize, b.ChunkOverlap)
	}

	// 导入一个文本文件以便验证统计和级联删除。
	docPath := filepath.Join(t.TempDir(), "policy.txt")
	if err := os.WriteFile(docPath, []byte("本店支持七天无理由退货。"), 0o644); err != nil {
		t.Fatalf("write file: %v", err)
	}
	res, err := svc.ImportDocuments(context.Background(), b.ID, []string{docPath})
	if err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}
	if len(res.Documents) != 1 {
		t.Fatalf("expected 1 doc, got %#v", res)
	}

	bases, err := svc.ListBases()
	if err != nil {
		t.Fatalf("ListBases: %v", err)
	}
	if len(bases) != 1 || bases[0].DocCount != 1 || bases[0].ChunkCount != 1 || bases[0].VectorCount != 0 {
		t.Fatalf("unexpected base stats: %#v", bases)
	}

	renamed, err := svc.RenameBase(b.ID, "售后知识库", "已更新描述")
	if err != nil {
		t.Fatalf("RenameBase: %v", err)
	}
	if renamed.Name != "售后知识库" || renamed.Description != "已更新描述" || renamed.DocCount != 1 {
		t.Fatalf("unexpected renamed base: %#v", renamed)
	}

	if err := svc.DeleteBase(b.ID); err != nil {
		t.Fatalf("DeleteBase: %v", err)
	}

	var docCnt, chunkCnt int
	if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM kb_documents`).Scan(&docCnt); err != nil {
		t.Fatal(err)
	}
	if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM kb_chunks`).Scan(&chunkCnt); err != nil {
		t.Fatal(err)
	}
	if docCnt != 0 || chunkCnt != 0 {
		t.Fatalf("expected cascade delete to clear docs/chunks, got docs=%d chunks=%d", docCnt, chunkCnt)
	}
}

func TestService_ImportPureGoFormatsWithBOM(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("纯文本库", "", 120, 20)
	if err != nil {
		t.Fatalf("CreateBase: %v", err)
	}

	dir := t.TempDir()
	txtPath := filepath.Join(dir, "guide.txt")
	mdPath := filepath.Join(dir, "faq.md")
	jsonPath := filepath.Join(dir, "items.json")
	jsonlPath := filepath.Join(dir, "logs.jsonl")
	csvPath := filepath.Join(dir, "table.csv")

	_ = os.WriteFile(txtPath, append([]byte{0xEF, 0xBB, 0xBF}, []byte("退货流程说明：联系客服申请退货。")...), 0o644)
	_ = os.WriteFile(mdPath, []byte("# 常见问题\n\n支持开具增值税电子普通发票。"), 0o644)
	_ = os.WriteFile(jsonPath, []byte(`{"product":"MLX 工作台","license":"MIT"}`), 0o644)
	_ = os.WriteFile(jsonlPath, []byte("{\"q\":\"端口\",\"a\":\"18080\"}\n"), 0o644)
	_ = os.WriteFile(csvPath, []byte("城市,时效\n北京,次日达\n"), 0o644)

	res, err := svc.ImportDocuments(context.Background(), b.ID, []string{txtPath, mdPath, jsonPath, jsonlPath, csvPath})
	if err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}
	if len(res.Documents) != 5 {
		t.Fatalf("expected 5 imported documents, got %d (warnings=%#v)", len(res.Documents), res.Warnings)
	}
	for _, d := range res.Documents {
		if d.ChunkCount < 1 || d.IndexedWithVec {
			t.Fatalf("unexpected doc state without helper: %#v", d)
		}
		if d.Status != "partial" && d.Status != "ready" {
			t.Fatalf("unexpected status %q for %s", d.Status, d.FileName)
		}
	}

	// 验证 BM25 搜索可命中去除了 BOM 的文本，且返回 mode="bm25"。
	sr, err := svc.Search(context.Background(), b.ID, "退货流程", 4)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if sr.Mode != "bm25" || len(sr.Citations) == 0 {
		t.Fatalf("expected bm25 citations, got %#v", sr)
	}
	if strings.ContainsRune(sr.Citations[0].Content, '\ufeff') {
		t.Fatalf("BOM leaked into chunk content: %q", sr.Citations[0].Content)
	}
	if sr.Citations[0].DocName != "guide.txt" {
		t.Fatalf("expected guide.txt first, got %#v", sr.Citations[0])
	}

	// 验证删除单个文档。
	if err := svc.DeleteDocument(res.Documents[0].ID); err != nil {
		t.Fatalf("DeleteDocument: %v", err)
	}
	docs, err := svc.ListDocuments(b.ID)
	if err != nil {
		t.Fatalf("ListDocuments: %v", err)
	}
	if len(docs) != 4 {
		t.Fatalf("expected 4 docs after delete, got %d", len(docs))
	}
}

func TestService_ImportPDFDOCXAndHybridSearchWithFakeHelper(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("混合检索库", "", 200, 30)
	if err != nil {
		t.Fatalf("CreateBase: %v", err)
	}

	dir := t.TempDir()
	pdfPath := filepath.Join(dir, "-report.pdf")
	docxPath := filepath.Join(dir, "spec.docx")
	_ = os.WriteFile(pdfPath, []byte("%PDF-fake"), 0o644)
	_ = os.WriteFile(docxPath, []byte("PK-fake"), 0o644)

	var seenExtractFlag string
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		switch args[0] {
		case "extract":
			seenExtractFlag = args[1]
			if strings.HasSuffix(args[1], ".pdf") {
				return json.Marshal(map[string]any{"event": "result", "text": "保修期为二十四个月，涵盖主板与电池。", "pages": 2})
			}
			return json.Marshal(map[string]any{"event": "result", "text": "苹果笔记本部署本地大模型指南。", "pages": 1})
		case "embed":
			var texts []string
			if err := json.Unmarshal(stdinData, &texts); err != nil {
				return nil, err
			}
			vecs := make([][]float32, len(texts))
			for i, txt := range texts {
				if strings.Contains(txt, "保修") || strings.Contains(txt, "坏了怎么办") {
					vecs[i] = []float32{1, 0, 0, 0}
				} else {
					vecs[i] = []float32{0, 1, 0, 0}
				}
			}
			return json.Marshal(map[string]any{"event": "result", "dim": 4, "vectors": vecs})
		default:
			return nil, errors.New("unexpected helper cmd")
		}
	}

	res, err := svc.ImportDocuments(context.Background(), b.ID, []string{pdfPath, docxPath})
	if err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}
	if seenExtractFlag == "" || !strings.HasPrefix(seenExtractFlag, "--file=") {
		t.Fatalf("expected --file= flag for safe dash-prefixed filenames, got %q", seenExtractFlag)
	}
	if len(res.Documents) != 2 || len(res.Warnings) != 0 {
		t.Fatalf("expected 2 docs with 0 warnings, got docs=%#v warnings=%#v", res.Documents, res.Warnings)
	}
	for _, d := range res.Documents {
		if !d.IndexedWithVec || d.Status != "ready" {
			t.Fatalf("expected ready vector-indexed doc, got %#v", d)
		}
	}

	// 纯语义命中（无字面重合）：查询"坏了怎么办"应通过向量路命中"保修期"文档，模式 hybrid。
	sr, err := svc.Search(context.Background(), b.ID, "坏了怎么办", 4)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if sr.Mode != "hybrid" || len(sr.Citations) != 1 {
		t.Fatalf("expected 1 hybrid citation above cosine threshold, got %#v", sr)
	}
	if sr.Citations[0].DocName != "-report.pdf" || sr.Citations[0].Mode != "hybrid" {
		t.Fatalf("unexpected top citation: %#v", sr.Citations[0])
	}
}

func TestService_HelperFailureFallbackAndCorruptedBlobSkip(t *testing.T) {
	svc, database, _ := newTestKBService(t)
	b, err := svc.CreateBase("降级测试库", "", 200, 30)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	txt1 := filepath.Join(dir, "a.txt")
	txt2 := filepath.Join(dir, "b.txt")
	_ = os.WriteFile(txt1, []byte("本地部署支持离线运行。"), 0o644)
	_ = os.WriteFile(txt2, []byte("发票开具需要提供抬头与税号。"), 0o644)

	// 先用正常 helper 导入。
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		var texts []string
		_ = json.Unmarshal(stdinData, &texts)
		vecs := make([][]float32, len(texts))
		for i := range texts {
			vecs[i] = []float32{1, 0, 0, 0}
		}
		return json.Marshal(map[string]any{"event": "result", "dim": 4, "vectors": vecs})
	}
	if _, err := svc.ImportDocuments(context.Background(), b.ID, []string{txt1, txt2}); err != nil {
		t.Fatal(err)
	}

	// 人为破坏其中一条 BLOB（截断为 3 字节）与另一条写入 NaN。
	var id1, id2 string
	rows, err := database.SQL().Query(`SELECT id FROM kb_chunks WHERE kb_id = ? ORDER BY id ASC`, b.ID)
	if err != nil {
		t.Fatal(err)
	}
	ids := []string{}
	for rows.Next() {
		var id string
		_ = rows.Scan(&id)
		ids = append(ids, id)
	}
	_ = rows.Close()
	id1, id2 = ids[0], ids[1]

	if _, err := database.SQL().Exec(`UPDATE kb_chunks SET embedding = ? WHERE id = ?`, []byte{1, 2, 3}, id1); err != nil {
		t.Fatal(err)
	}
	nanBlob := EncodeVector([]float32{float32(math.NaN()), 0, 0, 0})
	if _, err := database.SQL().Exec(`UPDATE kb_chunks SET embedding = ? WHERE id = ?`, nanBlob, id2); err != nil {
		t.Fatal(err)
	}

	// 当所有向量都损坏时，Search 应优雅跳过损坏 BLOB 并降级为 bm25 而非崩溃。
	sr, err := svc.Search(context.Background(), b.ID, "离线运行", 4)
	if err != nil {
		t.Fatalf("Search should not fail on corrupted BLOBs: %v", err)
	}
	if sr.Mode != "bm25" || len(sr.Citations) != 1 || !strings.Contains(sr.Citations[0].Content, "离线运行") {
		t.Fatalf("expected bm25 fallback on corrupted BLOBs, got %#v", sr)
	}

	// helper 故障时同样平滑降级 bm25 并返回 warning。
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		return nil, errorsx.New(errorsx.CodeMissingDependency, "未安装知识库组件", "no python")
	}
	sr, err = svc.Search(context.Background(), b.ID, "发票开具", 4)
	if err != nil {
		t.Fatalf("Search should fall back when helper fails: %v", err)
	}
	if sr.Mode != "bm25" || sr.Warning == "" || len(sr.Citations) != 1 {
		t.Fatalf("expected bm25 fallback with warning, got %#v", sr)
	}

	// 导入 PDF 遇到 helper 失败时不得中断整批，应在 Warnings 中给出中文提示。
	pdfPath := filepath.Join(dir, "broken.pdf")
	_ = os.WriteFile(pdfPath, []byte("%PDF"), 0o644)
	txt3 := filepath.Join(dir, "ok.txt")
	_ = os.WriteFile(txt3, []byte("正常导入的纯文本。"), 0o644)
	imp, err := svc.ImportDocuments(context.Background(), b.ID, []string{pdfPath, txt3})
	if err != nil {
		t.Fatalf("ImportDocuments should not abort batch: %v", err)
	}
	if len(imp.Warnings) == 0 {
		t.Fatalf("expected warning for failed PDF extract, got %#v", imp)
	}
	foundOK := false
	for _, d := range imp.Documents {
		if d.FileName == "ok.txt" && d.ChunkCount == 1 {
			foundOK = true
		}
	}
	if !foundOK {
		t.Fatalf("expected ok.txt imported despite PDF failure, got %#v", imp.Documents)
	}
}

func TestService_BackfillEmbeddings(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("补建向量库", "", 100, 10)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	docPath := filepath.Join(dir, "notes.txt")
	_ = os.WriteFile(docPath, []byte("第一段测试补建向量索引能力。\n\n第二段同样用于验证进度回调与状态更新。"), 0o644)

	// 无 helper 环境导入，初始 VectorCount == 0。
	if _, err := svc.ImportDocuments(context.Background(), b.ID, []string{docPath}); err != nil {
		t.Fatal(err)
	}
	bases, _ := svc.ListBases()
	if bases[0].VectorCount != 0 || bases[0].ChunkCount == 0 {
		t.Fatalf("expected 0 vectors initially, got %#v", bases[0])
	}

	// helper 未就绪时 BackfillEmbeddings 返回 errorsx.AppError。
	_, err = svc.BackfillEmbeddings(context.Background(), b.ID, nil)
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError when helper missing, got %T: %v", err, err)
	}

	// 注入假 embedder 后补建向量。
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		var texts []string
		_ = json.Unmarshal(stdinData, &texts)
		vecs := make([][]float32, len(texts))
		for i := range texts {
			vecs[i] = []float32{0.6, 0.8, 0, 0}
		}
		return json.Marshal(map[string]any{"event": "result", "dim": 4, "vectors": vecs})
	}

	var lastDone, lastTotal int
	bf, err := svc.BackfillEmbeddings(context.Background(), b.ID, func(done, total int) {
		lastDone, lastTotal = done, total
	})
	if err != nil {
		t.Fatalf("BackfillEmbeddings: %v", err)
	}
	if bf.Updated != bases[0].ChunkCount || bf.Failed != 0 {
		t.Fatalf("unexpected backfill result: %#v (want %d updated)", bf, bases[0].ChunkCount)
	}
	if lastDone != lastTotal || lastTotal != bases[0].ChunkCount {
		t.Fatalf("unexpected progress callback: %d/%d", lastDone, lastTotal)
	}

	bases, _ = svc.ListBases()
	if bases[0].VectorCount != bases[0].ChunkCount {
		t.Fatalf("expected all chunks vectorized, got %#v", bases[0])
	}
	docs, _ := svc.ListDocuments(b.ID)
	if !docs[0].IndexedWithVec || docs[0].Status != "ready" {
		t.Fatalf("expected doc indexed_with_vec=true and status=ready, got %#v", docs[0])
	}
}

func TestService_BackfillEmbeddingsPartialStatusOnCancel(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("部分补建库", "", 200, 20)
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	const totalDocs = embedBatchSize + 1
	paths := make([]string, totalDocs)
	for i := 0; i < totalDocs; i++ {
		p := filepath.Join(dir, fmt.Sprintf("doc-%02d.txt", i))
		if err := os.WriteFile(p, []byte(fmt.Sprintf("第 %d 篇文档用于测试中途取消状态刷新。", i)), 0o644); err != nil {
			t.Fatal(err)
		}
		paths[i] = p
	}

	if _, err := svc.ImportDocuments(context.Background(), b.ID, paths); err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}

	batchCalls := 0
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		batchCalls++
		if batchCalls == 2 {
			return nil, context.Canceled
		}
		var texts []string
		if err := json.Unmarshal(stdinData, &texts); err != nil {
			return nil, err
		}
		vecs := make([][]float32, len(texts))
		for i := range texts {
			vecs[i] = []float32{1, 0, 0, 0}
		}
		return json.Marshal(map[string]any{"event": "result", "dim": 4, "vectors": vecs})
	}

	bf, err := svc.BackfillEmbeddings(context.Background(), b.ID, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if bf.Updated != embedBatchSize {
		t.Fatalf("expected %d updated in first batch, got %#v", embedBatchSize, bf)
	}

	docs, err := svc.ListDocuments(b.ID)
	if err != nil {
		t.Fatalf("ListDocuments: %v", err)
	}
	readyCount, partialCount := 0, 0
	for _, d := range docs {
		if d.IndexedWithVec && d.Status == "ready" {
			readyCount++
		} else if !d.IndexedWithVec && d.Status == "partial" {
			partialCount++
		} else {
			t.Fatalf("unexpected doc state: %#v", d)
		}
	}
	if readyCount != embedBatchSize || partialCount != 1 {
		t.Fatalf("expected %d ready and 1 partial after cancel, got ready=%d partial=%d", embedBatchSize, readyCount, partialCount)
	}
}

func TestService_SearchPropagatesCancel(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("取消检索库", "", 200, 20)
	if err != nil {
		t.Fatal(err)
	}

	docPath := filepath.Join(t.TempDir(), "item.txt")
	if err := os.WriteFile(docPath, []byte("本地语义向量检索取消测试内容。"), 0o644); err != nil {
		t.Fatal(err)
	}
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		return json.Marshal(map[string]any{"event": "result", "dim": 4, "vectors": [][]float32{{1, 0, 0, 0}}})
	}
	if _, err := svc.ImportDocuments(context.Background(), b.ID, []string{docPath}); err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}

	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		return nil, context.Canceled
	}
	if _, err := svc.Search(context.Background(), b.ID, "测试", 4); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected Search to propagate context.Canceled, got %v", err)
	}
}

func TestService_RejectOversizedPDFBeforeHelper(t *testing.T) {
	svc, _, _ := newTestKBService(t)
	b, err := svc.CreateBase("大文件拦截库", "", 200, 20)
	if err != nil {
		t.Fatal(err)
	}

	pdfPath := filepath.Join(t.TempDir(), "huge.pdf")
	f, err := os.Create(pdfPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(maxBinaryDocBytes + 1); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	called := false
	svc.runHelperFn = func(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
		called = true
		return nil, errors.New("helper should not be called for oversized pdf")
	}

	res, err := svc.ImportDocuments(context.Background(), b.ID, []string{pdfPath})
	if err != nil {
		t.Fatalf("ImportDocuments: %v", err)
	}
	if called {
		t.Fatal("expected oversized PDF to be rejected before calling helper")
	}
	if len(res.Documents) != 1 || res.Documents[0].Status != "failed" {
		t.Fatalf("expected 1 failed doc record, got %#v", res)
	}
	if !strings.Contains(res.Documents[0].ErrorSummary, "100 MB") {
		t.Fatalf("expected 100 MB limit hint, got %q", res.Documents[0].ErrorSummary)
	}
}

func TestKBHelperEnv(t *testing.T) {
	base := []string{
		"PATH=/usr/bin",
		"HOME=/tmp/home",
		"HF_TOKEN=secret-token",
		"HUGGING_FACE_HUB_TOKEN=legacy-secret",
		"PYTHONIOENCODING=ascii",
	}

	toMap := func(kvs []string) map[string]string {
		m := make(map[string]string, len(kvs))
		for _, kv := range kvs {
			if k, v, ok := strings.Cut(kv, "="); ok {
				m[k] = v
			}
		}
		return m
	}

	embedEnv := toMap(kbHelperEnv(base, "embed"))
	if _, exists := embedEnv["HF_TOKEN"]; exists {
		t.Fatalf("HF_TOKEN should be stripped for embed: %#v", embedEnv)
	}
	if _, exists := embedEnv["HUGGING_FACE_HUB_TOKEN"]; exists {
		t.Fatalf("HUGGING_FACE_HUB_TOKEN should be stripped for embed: %#v", embedEnv)
	}
	if embedEnv["HF_HUB_OFFLINE"] != "1" || embedEnv["NO_COLOR"] != "1" || embedEnv["PYTHONIOENCODING"] != "utf-8" || embedEnv["HF_HUB_DISABLE_TELEMETRY"] != "1" {
		t.Fatalf("unexpected embed env overrides: %#v", embedEnv)
	}
	if embedEnv["PATH"] != "/usr/bin" || embedEnv["HOME"] != "/tmp/home" {
		t.Fatalf("expected runtime env preserved: %#v", embedEnv)
	}

	extractEnv := toMap(kbHelperEnv(base, "extract"))
	if _, exists := extractEnv["HF_TOKEN"]; exists {
		t.Fatalf("HF_TOKEN should be stripped for extract: %#v", extractEnv)
	}
	if _, exists := extractEnv["HF_HUB_OFFLINE"]; exists {
		t.Fatalf("HF_HUB_OFFLINE should not be forced for extract: %#v", extractEnv)
	}
}

func TestDefaultRunHelper_WindowsExecutableCheck(t *testing.T) {
	svc, _, paths := newTestKBService(t)
	exePath := filepath.Join(t.TempDir(), "python.exe")
	if err := os.WriteFile(exePath, []byte("fake"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !env.IsExecutableFileForOS("windows", exePath) {
		t.Fatalf("expected non-0o111 .exe to be treated as executable on windows: %s", exePath)
	}
	if env.IsExecutableFileForOS("darwin", exePath) {
		t.Fatalf("expected non-0o111 .exe not to be treated as executable on darwin: %s", exePath)
	}

	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	envSvc := env.NewService(paths, config.NewStore(paths), tokens, nil)
	svc.envSvc = envSvc
	_, err := svc.defaultRunHelper(context.Background(), []string{"probe"}, nil)
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || appErr.Code != errorsx.CodeMissingDependency {
		t.Fatalf("expected CodeMissingDependency when kb python missing, got %T: %v", err, err)
	}
}
