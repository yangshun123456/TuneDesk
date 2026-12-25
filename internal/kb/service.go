package kb

import (
	"bytes"
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/python"
)

const (
	// DefaultTopK 是检索默认返回的引用片段数量。
	DefaultTopK = 4
	// MaxTopK 是单次检索允许返回的最大片段数量。
	MaxTopK = 20
	// DefaultMinCosine 是语义向量路参与融合的最小余弦相似度阈值，用于过滤无关噪声。
	DefaultMinCosine = 0.20

	embedBatchSize    = 32
	maxTextFileBytes  = 32 * 1024 * 1024 // 32 MiB
	maxBinaryDocBytes = 100 << 20        // 100 MiB
	maxHelperStdout   = 64 << 20         // 64 MiB
	helperTimeout     = 60 * time.Second
	maxErrSnippet     = 240
)

// KBBase 表示一个知识库及其文档/切片/向量覆盖统计。
type KBBase struct {
	ID           string `json:"id"`
	Name         string `json:"name"`
	Description  string `json:"description"`
	EmbedModel   string `json:"embed_model"`
	ChunkSize    int    `json:"chunk_size"`
	ChunkOverlap int    `json:"chunk_overlap"`
	DocCount     int    `json:"doc_count"`
	ChunkCount   int    `json:"chunk_count"`
	VectorCount  int    `json:"vector_count"`
	CreatedAt    int64  `json:"created_at"`
	UpdatedAt    int64  `json:"updated_at"`
}

// KBDocument 表示知识库内一条已导入（或失败记录）的文档。
type KBDocument struct {
	ID             string `json:"id"`
	KBID           string `json:"kb_id"`
	FileName       string `json:"file_name"`
	SourcePath     string `json:"source_path"`
	FileType       string `json:"file_type"`
	SizeBytes      int64  `json:"size_bytes"`
	ChunkCount     int    `json:"chunk_count"`
	IndexedWithVec bool   `json:"indexed_with_vec"`
	Status         string `json:"status"`
	ErrorSummary   string `json:"error_summary"`
	CreatedAt      int64  `json:"created_at"`
}

// KBChunk 表示知识库内一条文档切片。
type KBChunk struct {
	ID         string `json:"id"`
	KBID       string `json:"kb_id"`
	DocID      string `json:"doc_id"`
	ChunkIndex int    `json:"chunk_index"`
	Content    string `json:"content"`
	EmbedDim   int    `json:"embed_dim"`
	CreatedAt  int64  `json:"created_at"`
}

// Citation 表示检索命中的单条引用片段。
type Citation struct {
	DocID      string  `json:"doc_id"`
	DocName    string  `json:"doc_name"`
	ChunkID    string  `json:"chunk_id"`
	ChunkIndex int     `json:"chunk_index"`
	Content    string  `json:"content"`
	Score      float64 `json:"score"`
	Mode       string  `json:"mode"`
}

// SearchResult 描述单次知识库检索的模式、引用结果及可选降级提示。
type SearchResult struct {
	Mode      string     `json:"mode"`
	Citations []Citation `json:"citations"`
	Warning   string     `json:"warning,omitempty"`
}

// BackfillResult 描述补建向量索引的执行结果。
type BackfillResult struct {
	Updated int    `json:"updated"`
	Failed  int    `json:"failed"`
	Warning string `json:"warning,omitempty"`
}

// ImportDocResult 描述批量导入文档的结果与非致命提示。
type ImportDocResult struct {
	Documents []KBDocument `json:"documents"`
	Warnings  []string     `json:"warnings"`
}

type helperExtractResp struct {
	Event   string `json:"event"`
	Text    string `json:"text"`
	Pages   int    `json:"pages"`
	Message string `json:"message"`
}

type helperEmbedResp struct {
	Event   string      `json:"event"`
	Dim     int         `json:"dim"`
	Vectors [][]float32 `json:"vectors"`
	Message string      `json:"message"`
}

type helperErrorResp struct {
	Event   string `json:"event"`
	Message string `json:"message"`
}

type storedChunk struct {
	id         string
	docID      string
	docName    string
	chunkIndex int
	content    string
	embedding  []byte
	embedDim   int
}

// Service 提供本地知识库 CRUD、文档导入切片、向量补建与 BM25/混合检索能力。
type Service struct {
	paths    config.Paths
	settings *config.Store
	db       *db.DB
	envSvc   *env.Service

	// 测试注入钩子，用于替代真实 Python 子进程调用与模拟目标平台。
	goos        string
	runHelperFn func(ctx context.Context, args []string, stdinData []byte) ([]byte, error)
}

func (s *Service) effectiveGOOS() string {
	if s.goos != "" {
		return s.goos
	}
	return runtime.GOOS
}

// NewService 创建知识库服务实例。
func NewService(paths config.Paths, settings *config.Store, database *db.DB, envSvc *env.Service) *Service {
	return &Service{
		paths:    paths,
		settings: settings,
		db:       database,
		envSvc:   envSvc,
	}
}

// CreateBase 创建新的知识库，空参数自动采用默认切片配置与向量模型。
func (s *Service) CreateBase(name, description string, chunkSize, chunkOverlap int) (KBBase, error) {
	trimmedName := strings.TrimSpace(name)
	if trimmedName == "" {
		return KBBase{}, errorsx.New("kb_invalid_name", "知识库名称不能为空。", "empty kb name")
	}
	chunkSize, chunkOverlap = NormalizeChunkParams(chunkSize, chunkOverlap)
	now := time.Now().Unix()
	base := KBBase{
		ID:           newID(),
		Name:         trimmedName,
		Description:  strings.TrimSpace(description),
		EmbedModel:   env.DefaultKBEmbedModel,
		ChunkSize:    chunkSize,
		ChunkOverlap: chunkOverlap,
		CreatedAt:    now,
		UpdatedAt:    now,
	}

	_, err := s.db.SQL().Exec(`
		INSERT INTO kb_bases (id, name, description, embed_model, chunk_size, chunk_overlap, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?)
	`, base.ID, base.Name, base.Description, base.EmbedModel, base.ChunkSize, base.ChunkOverlap, base.CreatedAt, base.UpdatedAt)
	if err != nil {
		return KBBase{}, fmt.Errorf("创建知识库失败: %w", err)
	}
	return base, nil
}

// ListBases 返回全部知识库及其聚合文档数、切片数和已建向量切片数。
func (s *Service) ListBases() ([]KBBase, error) {
	rows, err := s.db.SQL().Query(`
		SELECT
			b.id,
			b.name,
			b.description,
			b.embed_model,
			b.chunk_size,
			b.chunk_overlap,
			COALESCE((SELECT COUNT(*) FROM kb_documents d WHERE d.kb_id = b.id), 0),
			COALESCE((SELECT COUNT(*) FROM kb_chunks c WHERE c.kb_id = b.id), 0),
			COALESCE((SELECT COUNT(*) FROM kb_chunks c WHERE c.kb_id = b.id AND c.embed_dim > 0 AND c.embedding IS NOT NULL), 0),
			b.created_at,
			b.updated_at
		FROM kb_bases b
		ORDER BY b.updated_at DESC, b.created_at DESC, b.id ASC
	`)
	if err != nil {
		return nil, fmt.Errorf("查询知识库列表失败: %w", err)
	}
	defer rows.Close()

	out := []KBBase{}
	for rows.Next() {
		var b KBBase
		if err := rows.Scan(
			&b.ID,
			&b.Name,
			&b.Description,
			&b.EmbedModel,
			&b.ChunkSize,
			&b.ChunkOverlap,
			&b.DocCount,
			&b.ChunkCount,
			&b.VectorCount,
			&b.CreatedAt,
			&b.UpdatedAt,
		); err != nil {
			return nil, fmt.Errorf("读取知识库记录失败: %w", err)
		}
		out = append(out, b)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历知识库列表失败: %w", err)
	}
	return out, nil
}

// RenameBase 更新知识库名称与描述并返回含统计信息的最新记录。
func (s *Service) RenameBase(id, name, description string) (KBBase, error) {
	trimmedID := strings.TrimSpace(id)
	trimmedName := strings.TrimSpace(name)
	if trimmedID == "" {
		return KBBase{}, errorsx.New("kb_not_found", "知识库 ID 不能为空。", "empty kb id")
	}
	if trimmedName == "" {
		return KBBase{}, errorsx.New("kb_invalid_name", "知识库名称不能为空。", "empty kb name")
	}

	now := time.Now().Unix()
	res, err := s.db.SQL().Exec(`
		UPDATE kb_bases
		SET name = ?, description = ?, updated_at = ?
		WHERE id = ?
	`, trimmedName, strings.TrimSpace(description), now, trimmedID)
	if err != nil {
		return KBBase{}, fmt.Errorf("重命名知识库失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return KBBase{}, fmt.Errorf("读取更新行数失败: %w", err)
	}
	if affected == 0 {
		return KBBase{}, errorsx.New("kb_not_found", "未找到指定知识库，可能已被删除。", "kb id not found: "+trimmedID)
	}
	return s.getBase(trimmedID)
}

// DeleteBase 删除指定知识库，关联文档与切片通过 SQLite 外键级联清理。
func (s *Service) DeleteBase(id string) error {
	trimmedID := strings.TrimSpace(id)
	if trimmedID == "" {
		return errorsx.New("kb_not_found", "知识库 ID 不能为空。", "empty kb id")
	}
	res, err := s.db.SQL().Exec(`DELETE FROM kb_bases WHERE id = ?`, trimmedID)
	if err != nil {
		return fmt.Errorf("删除知识库失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("读取删除行数失败: %w", err)
	}
	if affected == 0 {
		return errorsx.New("kb_not_found", "未找到指定知识库。", "kb id not found: "+trimmedID)
	}
	return nil
}

// ListDocuments 返回指定知识库下的全部文档列表。
func (s *Service) ListDocuments(kbID string) ([]KBDocument, error) {
	trimmedID := strings.TrimSpace(kbID)
	if trimmedID == "" {
		return nil, errorsx.New("kb_not_found", "知识库 ID 不能为空。", "empty kb id")
	}
	rows, err := s.db.SQL().Query(`
		SELECT id, kb_id, file_name, source_path, file_type, size_bytes, chunk_count, indexed_with_vec, status, COALESCE(error_summary, ''), created_at
		FROM kb_documents
		WHERE kb_id = ?
		ORDER BY created_at DESC, id ASC
	`, trimmedID)
	if err != nil {
		return nil, fmt.Errorf("查询文档列表失败: %w", err)
	}
	defer rows.Close()

	out := []KBDocument{}
	for rows.Next() {
		var d KBDocument
		var vecFlag int
		if err := rows.Scan(
			&d.ID,
			&d.KBID,
			&d.FileName,
			&d.SourcePath,
			&d.FileType,
			&d.SizeBytes,
			&d.ChunkCount,
			&vecFlag,
			&d.Status,
			&d.ErrorSummary,
			&d.CreatedAt,
		); err != nil {
			return nil, fmt.Errorf("读取文档记录失败: %w", err)
		}
		d.IndexedWithVec = vecFlag != 0
		out = append(out, d)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历文档列表失败: %w", err)
	}
	return out, nil
}

// DeleteDocument 删除单条文档，对应切片由外键级联删除。
func (s *Service) DeleteDocument(docID string) error {
	trimmedID := strings.TrimSpace(docID)
	if trimmedID == "" {
		return errorsx.New("kb_doc_not_found", "文档 ID 不能为空。", "empty doc id")
	}
	var kbID string
	if err := s.db.SQL().QueryRow(`SELECT kb_id FROM kb_documents WHERE id = ?`, trimmedID).Scan(&kbID); err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return errorsx.New("kb_doc_not_found", "未找到指定文档。", "doc id not found: "+trimmedID)
		}
		return fmt.Errorf("查询文档归属失败: %w", err)
	}
	res, err := s.db.SQL().Exec(`DELETE FROM kb_documents WHERE id = ?`, trimmedID)
	if err != nil {
		return fmt.Errorf("删除文档失败: %w", err)
	}
	if affected, _ := res.RowsAffected(); affected == 0 {
		return errorsx.New("kb_doc_not_found", "未找到指定文档。", "doc id not found: "+trimmedID)
	}
	_, _ = s.db.SQL().Exec(`UPDATE kb_bases SET updated_at = ? WHERE id = ?`, time.Now().Unix(), kbID)
	return nil
}

// ImportDocuments 批量导入文档并执行切片；向量环境就绪时自动写入 embedding，
// 未就绪或失败时优雅降级为关键词索引（BM25），单个文件失败不会中断其余文件。
func (s *Service) ImportDocuments(ctx context.Context, kbID string, filePaths []string) (ImportDocResult, error) {
	result := ImportDocResult{
		Documents: []KBDocument{},
		Warnings:  []string{},
	}
	base, err := s.getBase(strings.TrimSpace(kbID))
	if err != nil {
		return result, err
	}

	embedUnavailable := false
	embedWarned := false

	for _, rawPath := range filePaths {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		cleanPath := strings.TrimSpace(rawPath)
		if cleanPath == "" {
			continue
		}
		fileName := filepath.Base(cleanPath)
		ext := strings.ToLower(filepath.Ext(fileName))
		fileType := strings.TrimPrefix(ext, ".")
		if fileType == "" {
			fileType = "unknown"
		}

		info, statErr := os.Stat(cleanPath)
		if statErr != nil || !info.Mode().IsRegular() {
			msg := fmt.Sprintf("无法读取文件「%s」：文件不存在或不是常规文件。", fileName)
			result.Warnings = append(result.Warnings, msg)
			continue
		}

		text, extractErr := s.extractDocumentText(ctx, cleanPath, ext, info.Size())
		if extractErr != nil {
			msg := fmt.Sprintf("导入「%s」失败：%s", fileName, friendlyErrMessage(extractErr))
			result.Warnings = append(result.Warnings, msg)
			failedDoc := KBDocument{
				ID:           newID(),
				KBID:         base.ID,
				FileName:     fileName,
				SourcePath:   cleanPath,
				FileType:     fileType,
				SizeBytes:    info.Size(),
				ChunkCount:   0,
				Status:       "failed",
				ErrorSummary: friendlyErrMessage(extractErr),
				CreatedAt:    time.Now().Unix(),
			}
			if insErr := s.insertFailedDocument(failedDoc); insErr == nil {
				result.Documents = append(result.Documents, failedDoc)
			}
			continue
		}

		chunks := SplitText(text, base.ChunkSize, base.ChunkOverlap)
		if len(chunks) == 0 {
			msg := fmt.Sprintf("导入「%s」失败：文件内容为空或未提取到有效文本。", fileName)
			result.Warnings = append(result.Warnings, msg)
			failedDoc := KBDocument{
				ID:           newID(),
				KBID:         base.ID,
				FileName:     fileName,
				SourcePath:   cleanPath,
				FileType:     fileType,
				SizeBytes:    info.Size(),
				ChunkCount:   0,
				Status:       "failed",
				ErrorSummary: "文件内容为空或未提取到有效文本。",
				CreatedAt:    time.Now().Unix(),
			}
			if insErr := s.insertFailedDocument(failedDoc); insErr == nil {
				result.Documents = append(result.Documents, failedDoc)
			}
			continue
		}

		var vecs [][]float32
		embedDim := 0
		indexedWithVec := false
		docStatus := "ready"
		docErrSummary := ""

		if !embedUnavailable {
			embedded, embDim, embErr := s.embedInBatches(ctx, base.EmbedModel, chunks, nil)
			if embErr != nil {
				if errors.Is(embErr, context.Canceled) || errors.Is(embErr, context.DeadlineExceeded) {
					return result, embErr
				}
				embedUnavailable = true
				docStatus = "partial"
				docErrSummary = "仅建立关键词索引（BM25）：" + friendlyErrMessage(embErr)
				if !embedWarned {
					embedWarned = true
					result.Warnings = append(result.Warnings, fmt.Sprintf("语义向量暂不可用，已自动仅建立关键词索引（BM25）；安装组件并下载模型后可点击「补建向量」。原因：%s", friendlyErrMessage(embErr)))
				}
			} else {
				vecs = embedded
				embedDim = embDim
				indexedWithVec = embDim > 0 && len(embedded) == len(chunks)
			}
		} else {
			docStatus = "partial"
			docErrSummary = "仅建立关键词索引（BM25），未生成向量。"
		}

		doc := KBDocument{
			ID:             newID(),
			KBID:           base.ID,
			FileName:       fileName,
			SourcePath:     cleanPath,
			FileType:       fileType,
			SizeBytes:      info.Size(),
			ChunkCount:     len(chunks),
			IndexedWithVec: indexedWithVec,
			Status:         docStatus,
			ErrorSummary:   docErrSummary,
			CreatedAt:      time.Now().Unix(),
		}
		if err := s.insertDocumentWithChunks(doc, chunks, vecs, embedDim); err != nil {
			msg := fmt.Sprintf("保存「%s」切片到数据库失败：%s", fileName, err.Error())
			result.Warnings = append(result.Warnings, msg)
			continue
		}
		result.Documents = append(result.Documents, doc)
	}

	return result, nil
}

// BackfillEmbeddings 为知识库内尚未生成向量的切片（embed_dim=0 或 embedding IS NULL）补建向量并更新文档覆盖状态。
func (s *Service) BackfillEmbeddings(ctx context.Context, kbID string, onProgress func(done, total int)) (retResult BackfillResult, retErr error) {
	base, err := s.getBase(strings.TrimSpace(kbID))
	if err != nil {
		return BackfillResult{}, err
	}

	type pendingChunk struct {
		id      string
		docID   string
		content string
	}
	rows, err := s.db.SQL().Query(`
		SELECT id, doc_id, content
		FROM kb_chunks
		WHERE kb_id = ? AND (embed_dim = 0 OR embedding IS NULL)
		ORDER BY doc_id ASC, chunk_index ASC
	`, base.ID)
	if err != nil {
		return BackfillResult{}, fmt.Errorf("查询待补建切片失败: %w", err)
	}
	var pending []pendingChunk
	for rows.Next() {
		var p pendingChunk
		if err := rows.Scan(&p.id, &p.docID, &p.content); err != nil {
			_ = rows.Close()
			return BackfillResult{}, fmt.Errorf("读取待补建切片失败: %w", err)
		}
		pending = append(pending, p)
	}
	_ = rows.Close()
	if err := rows.Err(); err != nil {
		return BackfillResult{}, fmt.Errorf("遍历待补建切片失败: %w", err)
	}

	total := len(pending)
	if total == 0 {
		return BackfillResult{}, nil
	}

	var result BackfillResult
	var warnings []string
	done := 0
	affectedDocs := make(map[string]struct{})
	defer func() {
		if len(affectedDocs) == 0 {
			return
		}
		// 即使中途取消或后续批次出错，也要刷新已提交批次所属文档的向量状态，避免文档长期停留在 partial。
		if refreshErr := s.refreshDocumentsVecStatus(base.ID, affectedDocs); refreshErr != nil {
			if retErr == nil {
				retErr = refreshErr
			} else {
				retErr = errors.Join(retErr, refreshErr)
			}
			return
		}
		_, _ = s.db.SQL().Exec(`UPDATE kb_bases SET updated_at = ? WHERE id = ?`, time.Now().Unix(), base.ID)
	}()

	for start := 0; start < total; start += embedBatchSize {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		end := start + embedBatchSize
		if end > total {
			end = total
		}
		batch := pending[start:end]
		texts := make([]string, len(batch))
		for i, item := range batch {
			texts[i] = item.content
		}

		vecs, dim, embErr := s.embedTexts(ctx, base.EmbedModel, texts)
		if embErr != nil {
			if errors.Is(embErr, context.Canceled) || errors.Is(embErr, context.DeadlineExceeded) {
				return result, embErr
			}
			if start == 0 {
				var appErr errorsx.AppError
				if errors.As(embErr, &appErr) {
					return BackfillResult{}, appErr
				}
				return BackfillResult{}, errorsx.New(
					errorsx.CodeMissingDependency,
					"补建向量失败：请确认已安装知识库组件并下载向量模型后重试。"+friendlyErrMessage(embErr),
					embErr.Error(),
				)
			}
			result.Failed += len(batch)
			warnings = append(warnings, fmt.Sprintf("批次 %d-%d 补建失败：%s", start+1, end, friendlyErrMessage(embErr)))
			done += len(batch)
			if onProgress != nil {
				onProgress(done, total)
			}
			continue
		}

		tx, err := s.db.SQL().Begin()
		if err != nil {
			return result, fmt.Errorf("开启向量更新事务失败: %w", err)
		}
		stmt, err := tx.Prepare(`UPDATE kb_chunks SET embedding = ?, embed_dim = ? WHERE id = ?`)
		if err != nil {
			_ = tx.Rollback()
			return result, fmt.Errorf("准备向量更新语句失败: %w", err)
		}
		batchUpdated := 0
		batchFailed := 0
		for i, item := range batch {
			vec := vecs[i]
			if len(vec) != dim || !isFiniteVector(vec) {
				batchFailed++
				continue
			}
			if _, err := stmt.Exec(EncodeVector(vec), dim, item.id); err != nil {
				_ = stmt.Close()
				_ = tx.Rollback()
				return result, fmt.Errorf("写入切片向量失败: %w", err)
			}
			batchUpdated++
			affectedDocs[item.docID] = struct{}{}
		}
		_ = stmt.Close()
		if err := tx.Commit(); err != nil {
			return result, fmt.Errorf("提交向量更新事务失败: %w", err)
		}

		result.Updated += batchUpdated
		result.Failed += batchFailed
		done += len(batch)
		if onProgress != nil {
			onProgress(done, total)
		}
	}

	if len(warnings) > 0 {
		result.Warning = strings.Join(warnings, "；")
	}
	return result, nil
}

// Search 在指定知识库中执行 BM25 + 向量余弦 RRF 混合检索；
// 无有效向量、向量环境缺失或 helper 异常时自动平滑降级为 BM25 检索。
func (s *Service) Search(ctx context.Context, kbID, query string, topK int) (SearchResult, error) {
	base, err := s.getBase(strings.TrimSpace(kbID))
	if err != nil {
		return SearchResult{Mode: "bm25", Citations: []Citation{}}, err
	}

	trimmedQuery := strings.TrimSpace(query)
	if trimmedQuery == "" {
		return SearchResult{Mode: "bm25", Citations: []Citation{}}, nil
	}

	if topK <= 0 {
		topK = DefaultTopK
	}
	if topK > MaxTopK {
		topK = MaxTopK
	}

	chunks, err := s.loadChunks(base.ID)
	if err != nil {
		return SearchResult{Mode: "bm25", Citations: []Citation{}}, err
	}
	if len(chunks) == 0 {
		return SearchResult{Mode: "bm25", Citations: []Citation{}}, nil
	}

	poolSize := topK * 3
	if poolSize < 20 {
		poolSize = 20
	}

	byID := make(map[string]storedChunk, len(chunks))
	bm25Docs := make([]ScoredChunk, len(chunks))
	hasAnyVec := false
	for i, c := range chunks {
		byID[c.id] = c
		bm25Docs[i] = ScoredChunk{ID: c.id, Content: c.content}
		if c.embedDim > 0 && len(c.embedding) > 0 {
			hasAnyVec = true
		}
	}

	bm25Ranks := BM25Search(bm25Docs, trimmedQuery, poolSize)
	if !hasAnyVec {
		return SearchResult{
			Mode:      "bm25",
			Citations: ranksToCitations(bm25Ranks, byID, topK, "bm25"),
		}, nil
	}

	qVecs, qDim, embErr := s.embedTexts(ctx, base.EmbedModel, []string{trimmedQuery})
	if embErr != nil && (errors.Is(embErr, context.Canceled) || errors.Is(embErr, context.DeadlineExceeded)) {
		return SearchResult{}, embErr
	}
	if embErr != nil || len(qVecs) != 1 || qDim == 0 || !isFiniteVector(qVecs[0]) {
		reason := "向量计算返回无效结果"
		if embErr != nil {
			reason = friendlyErrMessage(embErr)
		}
		return SearchResult{
			Mode:      "bm25",
			Citations: ranksToCitations(bm25Ranks, byID, topK, "bm25"),
			Warning:   "语义向量检索暂不可用，已自动降级为关键词检索（BM25）：" + reason,
		}, nil
	}
	qVec := qVecs[0]

	validVecCount := 0
	var vecRanks []RankItem
	for _, c := range chunks {
		if c.embedDim <= 0 || len(c.embedding) == 0 {
			continue
		}
		if c.embedDim != qDim {
			continue
		}
		vec, ok := DecodeVector(c.embedding, qDim)
		if !ok {
			continue
		}
		validVecCount++
		sim := CosineSimilarity(qVec, vec)
		if sim >= DefaultMinCosine {
			vecRanks = append(vecRanks, RankItem{ID: c.id, Score: sim})
		}
	}

	if validVecCount == 0 {
		return SearchResult{
			Mode:      "bm25",
			Citations: ranksToCitations(bm25Ranks, byID, topK, "bm25"),
			Warning:   "知识库内向量索引无效或维度不匹配，已自动降级为关键词检索（BM25）。",
		}, nil
	}

	sort.Slice(vecRanks, func(i, j int) bool {
		if vecRanks[i].Score != vecRanks[j].Score {
			return vecRanks[i].Score > vecRanks[j].Score
		}
		return vecRanks[i].ID < vecRanks[j].ID
	})
	if len(vecRanks) > poolSize {
		vecRanks = vecRanks[:poolSize]
	}

	fused := RRFFuse(bm25Ranks, vecRanks, DefaultRRFK, topK)
	citations := make([]Citation, 0, len(fused))
	for _, f := range fused {
		c, ok := byID[f.ID]
		if !ok {
			continue
		}
		citations = append(citations, Citation{
			DocID:      c.docID,
			DocName:    c.docName,
			ChunkID:    c.id,
			ChunkIndex: c.chunkIndex,
			Content:    c.content,
			Score:      f.Score,
			Mode:       "hybrid",
		})
	}
	return SearchResult{
		Mode:      "hybrid",
		Citations: citations,
	}, nil
}

func ranksToCitations(ranks []RankItem, byID map[string]storedChunk, topK int, mode string) []Citation {
	if len(ranks) == 0 {
		return []Citation{}
	}
	limit := len(ranks)
	if topK > 0 && limit > topK {
		limit = topK
	}
	out := make([]Citation, 0, limit)
	for _, r := range ranks[:limit] {
		c, ok := byID[r.ID]
		if !ok {
			continue
		}
		out = append(out, Citation{
			DocID:      c.docID,
			DocName:    c.docName,
			ChunkID:    c.id,
			ChunkIndex: c.chunkIndex,
			Content:    c.content,
			Score:      r.Score,
			Mode:       mode,
		})
	}
	return out
}

func (s *Service) getBase(id string) (KBBase, error) {
	if id == "" {
		return KBBase{}, errorsx.New("kb_not_found", "知识库 ID 不能为空。", "empty kb id")
	}
	var b KBBase
	err := s.db.SQL().QueryRow(`
		SELECT
			b.id,
			b.name,
			b.description,
			b.embed_model,
			b.chunk_size,
			b.chunk_overlap,
			COALESCE((SELECT COUNT(*) FROM kb_documents d WHERE d.kb_id = b.id), 0),
			COALESCE((SELECT COUNT(*) FROM kb_chunks c WHERE c.kb_id = b.id), 0),
			COALESCE((SELECT COUNT(*) FROM kb_chunks c WHERE c.kb_id = b.id AND c.embed_dim > 0 AND c.embedding IS NOT NULL), 0),
			b.created_at,
			b.updated_at
		FROM kb_bases b
		WHERE b.id = ?
	`, id).Scan(
		&b.ID,
		&b.Name,
		&b.Description,
		&b.EmbedModel,
		&b.ChunkSize,
		&b.ChunkOverlap,
		&b.DocCount,
		&b.ChunkCount,
		&b.VectorCount,
		&b.CreatedAt,
		&b.UpdatedAt,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return KBBase{}, errorsx.New("kb_not_found", "未找到指定知识库，可能已被删除。", "kb id not found: "+id)
	}
	if err != nil {
		return KBBase{}, fmt.Errorf("查询知识库失败: %w", err)
	}
	return b, nil
}

func (s *Service) loadChunks(kbID string) ([]storedChunk, error) {
	rows, err := s.db.SQL().Query(`
		SELECT c.id, c.doc_id, d.file_name, c.chunk_index, c.content, c.embedding, c.embed_dim
		FROM kb_chunks c
		JOIN kb_documents d ON d.id = c.doc_id
		WHERE c.kb_id = ?
		ORDER BY c.doc_id ASC, c.chunk_index ASC
	`, kbID)
	if err != nil {
		return nil, fmt.Errorf("读取知识库切片失败: %w", err)
	}
	defer rows.Close()

	var out []storedChunk
	for rows.Next() {
		var c storedChunk
		if err := rows.Scan(&c.id, &c.docID, &c.docName, &c.chunkIndex, &c.content, &c.embedding, &c.embedDim); err != nil {
			return nil, fmt.Errorf("扫描切片记录失败: %w", err)
		}
		out = append(out, c)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历切片记录失败: %w", err)
	}
	return out, nil
}

func (s *Service) insertFailedDocument(doc KBDocument) error {
	_, err := s.db.SQL().Exec(`
		INSERT INTO kb_documents (id, kb_id, file_name, source_path, file_type, size_bytes, chunk_count, indexed_with_vec, status, error_summary, created_at)
		VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
	`, doc.ID, doc.KBID, doc.FileName, doc.SourcePath, doc.FileType, doc.SizeBytes, doc.Status, doc.ErrorSummary, doc.CreatedAt)
	return err
}

func (s *Service) insertDocumentWithChunks(doc KBDocument, chunks []string, vecs [][]float32, embedDim int) error {
	tx, err := s.db.SQL().Begin()
	if err != nil {
		return err
	}
	vecFlag := 0
	if doc.IndexedWithVec {
		vecFlag = 1
	}
	if _, err := tx.Exec(`
		INSERT INTO kb_documents (id, kb_id, file_name, source_path, file_type, size_bytes, chunk_count, indexed_with_vec, status, error_summary, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, doc.ID, doc.KBID, doc.FileName, doc.SourcePath, doc.FileType, doc.SizeBytes, doc.ChunkCount, vecFlag, doc.Status, doc.ErrorSummary, doc.CreatedAt); err != nil {
		_ = tx.Rollback()
		return err
	}

	stmt, err := tx.Prepare(`
		INSERT INTO kb_chunks (id, kb_id, doc_id, chunk_index, content, embedding, embed_dim, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?)
	`)
	if err != nil {
		_ = tx.Rollback()
		return err
	}
	defer stmt.Close()

	for i, content := range chunks {
		var blob any
		dim := 0
		if doc.IndexedWithVec && i < len(vecs) && len(vecs[i]) == embedDim && isFiniteVector(vecs[i]) {
			blob = EncodeVector(vecs[i])
			dim = embedDim
		}
		if _, err := stmt.Exec(newID(), doc.KBID, doc.ID, i, content, blob, dim, doc.CreatedAt); err != nil {
			_ = tx.Rollback()
			return err
		}
	}

	if _, err := tx.Exec(`UPDATE kb_bases SET updated_at = ? WHERE id = ?`, time.Now().Unix(), doc.KBID); err != nil {
		_ = tx.Rollback()
		return err
	}
	return tx.Commit()
}

func (s *Service) refreshDocumentsVecStatus(kbID string, docIDs map[string]struct{}) error {
	tx, err := s.db.SQL().Begin()
	if err != nil {
		return fmt.Errorf("开启文档状态更新事务失败: %w", err)
	}
	for docID := range docIDs {
		var total, missing int
		if err := tx.QueryRow(`
			SELECT
				COUNT(*),
				COALESCE(SUM(CASE WHEN embed_dim = 0 OR embedding IS NULL THEN 1 ELSE 0 END), 0)
			FROM kb_chunks
			WHERE kb_id = ? AND doc_id = ?
		`, kbID, docID).Scan(&total, &missing); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("统计文档向量状态失败: %w", err)
		}
		if total > 0 && missing == 0 {
			if _, err := tx.Exec(`
				UPDATE kb_documents
				SET indexed_with_vec = 1, status = 'ready', error_summary = ''
				WHERE id = ? AND kb_id = ?
			`, docID, kbID); err != nil {
				_ = tx.Rollback()
				return fmt.Errorf("更新文档向量状态失败: %w", err)
			}
		}
	}
	return tx.Commit()
}

func (s *Service) extractDocumentText(ctx context.Context, path, ext string, sizeBytes int64) (string, error) {
	switch ext {
	case ".txt", ".md", ".markdown", ".csv", ".json", ".jsonl":
		if sizeBytes > maxTextFileBytes {
			return "", errorsx.New("kb_file_too_large", fmt.Sprintf("文件超过大小上限（%d MB）。", maxTextFileBytes/(1024*1024)), fmt.Sprintf("file size %d > %d", sizeBytes, maxTextFileBytes))
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return "", fmt.Errorf("读取文件失败: %w", err)
		}
		raw = bytes.TrimPrefix(raw, []byte{0xEF, 0xBB, 0xBF})
		if !utf8.Valid(raw) {
			return "", errorsx.New("kb_invalid_utf8", "文件不是有效的 UTF-8 编码，请另存为 UTF-8 后重试。", "invalid utf-8 in "+path)
		}
		return string(raw), nil
	case ".pdf", ".docx":
		if sizeBytes > maxBinaryDocBytes {
			return "", errorsx.New("kb_file_too_large", fmt.Sprintf("文件超过大小上限（%d MB）。", maxBinaryDocBytes/(1024*1024)), fmt.Sprintf("file size %d > %d", sizeBytes, maxBinaryDocBytes))
		}
		out, err := s.callHelper(ctx, []string{"extract", "--file=" + path}, nil)
		if err != nil {
			return "", err
		}
		line := lastJSONLine(out)
		if line == nil {
			return "", errorsx.New(errorsx.CodeUnknown, "文档解析脚本未返回有效结果。", string(out))
		}
		var resp helperExtractResp
		if err := json.Unmarshal(line, &resp); err != nil {
			return "", errorsx.New(errorsx.CodeUnknown, "解析文档提取结果失败。", string(out))
		}
		if resp.Event == "error" {
			return "", errorsx.New(classifyHelperError(resp.Message), resp.Message, resp.Message)
		}
		return resp.Text, nil
	default:
		display := ext
		if display == "" {
			display = "无扩展名"
		}
		return "", errorsx.New("kb_unsupported_format", fmt.Sprintf("不支持的文件格式（%s），仅支持 TXT/MD/CSV/JSON/JSONL/PDF/DOCX。", display), "unsupported ext: "+ext)
	}
}

func (s *Service) embedInBatches(ctx context.Context, modelName string, texts []string, onProgress func(done, total int)) ([][]float32, int, error) {
	if len(texts) == 0 {
		return nil, 0, nil
	}
	all := make([][]float32, 0, len(texts))
	dim := 0
	for start := 0; start < len(texts); start += embedBatchSize {
		end := start + embedBatchSize
		if end > len(texts) {
			end = len(texts)
		}
		vecs, batchDim, err := s.embedTexts(ctx, modelName, texts[start:end])
		if err != nil {
			return nil, 0, err
		}
		if dim == 0 {
			dim = batchDim
		} else if batchDim != dim {
			return nil, 0, errorsx.New(errorsx.CodeUnknown, "向量模型返回了不一致的向量维度。", fmt.Sprintf("dim mismatch: %d vs %d", dim, batchDim))
		}
		all = append(all, vecs...)
		if onProgress != nil {
			onProgress(len(all), len(texts))
		}
	}
	return all, dim, nil
}

func (s *Service) embedTexts(ctx context.Context, modelName string, texts []string) ([][]float32, int, error) {
	if len(texts) == 0 {
		return nil, 0, nil
	}
	if strings.TrimSpace(modelName) == "" {
		modelName = env.DefaultKBEmbedModel
	}
	payload, err := json.Marshal(texts)
	if err != nil {
		return nil, 0, err
	}
	args := []string{
		"embed",
		"--model=" + modelName,
		"--cache-dir=" + s.kbModelsDir(),
	}
	out, err := s.callHelper(ctx, args, payload)
	if err != nil {
		return nil, 0, err
	}
	line := lastJSONLine(out)
	if line == nil {
		return nil, 0, errorsx.New(errorsx.CodeUnknown, "向量计算脚本未返回有效结果。", string(out))
	}
	var resp helperEmbedResp
	if err := json.Unmarshal(line, &resp); err != nil {
		return nil, 0, errorsx.New(errorsx.CodeUnknown, "解析向量结果 JSON 失败。", string(out))
	}
	if resp.Event == "error" {
		return nil, 0, errorsx.New(classifyHelperError(resp.Message), resp.Message, resp.Message)
	}
	if len(resp.Vectors) != len(texts) {
		return nil, 0, errorsx.New(errorsx.CodeUnknown, "向量数量与输入切片数量不一致。", fmt.Sprintf("got %d vectors for %d texts", len(resp.Vectors), len(texts)))
	}
	dim := resp.Dim
	if dim == 0 && len(resp.Vectors) > 0 {
		dim = len(resp.Vectors[0])
	}
	if dim <= 0 {
		return nil, 0, errorsx.New(errorsx.CodeUnknown, "向量模型返回了空向量。", string(out))
	}
	for _, vec := range resp.Vectors {
		if len(vec) != dim || !isFiniteVector(vec) {
			return nil, 0, errorsx.New(errorsx.CodeUnknown, "向量结果包含无效数值或维度不一致。", string(out))
		}
	}
	return resp.Vectors, dim, nil
}

func (s *Service) kbModelsDir() string {
	if s.envSvc != nil && strings.TrimSpace(s.envSvc.KBModelsDir()) != "" {
		return s.envSvc.KBModelsDir()
	}
	return s.paths.KBModelsDir
}

func (s *Service) callHelper(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
	if s.runHelperFn != nil {
		return s.runHelperFn(ctx, args, stdinData)
	}
	return s.defaultRunHelper(ctx, args, stdinData)
}

func (s *Service) defaultRunHelper(ctx context.Context, args []string, stdinData []byte) ([]byte, error) {
	if s.envSvc == nil {
		return nil, errorsx.New(
			errorsx.CodeMissingDependency,
			"知识库组件尚未安装：请先在「知识库」或「环境设置」中一键安装知识库组件。",
			"envSvc is nil",
		)
	}
	pyPath := s.envSvc.KBPythonPath()
	if !env.IsExecutableFileForOS(s.effectiveGOOS(), pyPath) {
		return nil, errorsx.New(
			errorsx.CodeMissingDependency,
			"知识库组件尚未安装：请先在「知识库」或「环境设置」中一键安装知识库组件。",
			"kb python not found or not executable: "+pyPath,
		)
	}
	if err := python.SyncScripts(s.paths.ScriptsDir); err != nil {
		return nil, fmt.Errorf("同步 kb_helper.py 失败: %w", err)
	}
	scriptPath := filepath.Join(s.paths.ScriptsDir, "kb_helper.py")

	cmdCtx, cancel := context.WithTimeout(ctx, helperTimeout)
	defer cancel()

	cmdArgs := append([]string{scriptPath}, args...)
	cmd := exec.CommandContext(cmdCtx, pyPath, cmdArgs...)
	env.HideCmdWindow(cmd)
	subcmd := ""
	if len(args) > 0 {
		subcmd = args[0]
	}
	cmd.Env = kbHelperEnv(os.Environ(), subcmd)
	if len(stdinData) > 0 {
		cmd.Stdin = bytes.NewReader(stdinData)
	}

	stdout := limitedBuffer{limit: maxHelperStdout}
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		if stdout.overflow {
			return nil, errorsx.New("kb_file_too_large", fmt.Sprintf("文档提取结果超过大小上限（%d MB），请拆分文档后重试。", maxHelperStdout/(1024*1024)), "helper stdout exceeded size limit")
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if cmdCtx.Err() != nil {
			return nil, fmt.Errorf("知识库辅助脚本执行超时: %w", cmdCtx.Err())
		}
		if line := lastJSONLine(stdout.buf.Bytes()); line != nil {
			var errResp helperErrorResp
			if json.Unmarshal(line, &errResp) == nil && strings.TrimSpace(errResp.Message) != "" {
				raw := strings.TrimSpace(errResp.Message + "\n" + stderr.String())
				return nil, errorsx.New(classifyHelperError(errResp.Message), errResp.Message, raw)
			}
		}
		raw := strings.TrimSpace(stderr.String())
		if raw == "" {
			raw = err.Error()
		}
		return nil, errorsx.Translate(raw)
	}
	return stdout.buf.Bytes(), nil
}

type limitedBuffer struct {
	buf      bytes.Buffer
	limit    int
	overflow bool
}

func (l *limitedBuffer) Write(p []byte) (int, error) {
	if l.limit <= 0 {
		return l.buf.Write(p)
	}
	rem := l.limit - l.buf.Len()
	if rem <= 0 {
		l.overflow = true
		return 0, errors.New("output exceeds size limit")
	}
	if len(p) > rem {
		_, _ = l.buf.Write(p[:rem])
		l.overflow = true
		return rem, errors.New("output exceeds size limit")
	}
	return l.buf.Write(p)
}

func kbHelperEnv(base []string, subcmd string) []string {
	filtered := make([]string, 0, len(base))
	for _, entry := range base {
		k, _, ok := strings.Cut(entry, "=")
		if ok && (k == "HF_TOKEN" || k == "HUGGING_FACE_HUB_TOKEN") {
			continue
		}
		filtered = append(filtered, entry)
	}
	updates := map[string]string{
		"NO_COLOR":                 "1",
		"PYTHONIOENCODING":         "utf-8",
		"HF_HUB_DISABLE_TELEMETRY": "1",
	}
	if subcmd == "embed" {
		updates["HF_HUB_OFFLINE"] = "1"
	}
	return ensureEnvKV(filtered, updates)
}

func ensureEnvKV(base []string, updates map[string]string) []string {
	out := make([]string, 0, len(base)+len(updates))
	seen := make(map[string]bool, len(updates))
	for _, entry := range base {
		k, _, ok := strings.Cut(entry, "=")
		if ok {
			if v, replace := updates[k]; replace {
				out = append(out, k+"="+v)
				seen[k] = true
				continue
			}
		}
		out = append(out, entry)
	}
	for k, v := range updates {
		if !seen[k] {
			out = append(out, k+"="+v)
		}
	}
	return out
}

func lastJSONLine(data []byte) []byte {
	lines := bytes.Split(bytes.TrimSpace(data), []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		line := bytes.TrimSpace(lines[i])
		if len(line) > 0 && line[0] == '{' {
			return line
		}
	}
	return nil
}

func isFiniteVector(vec []float32) bool {
	if len(vec) == 0 {
		return false
	}
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}

func classifyHelperError(msg string) string {
	lower := strings.ToLower(msg)
	if strings.Contains(msg, "未安装") ||
		strings.Contains(lower, "local_files_only") ||
		strings.Contains(lower, "could not find") ||
		strings.Contains(lower, "no such file") ||
		strings.Contains(lower, "offline") {
		return errorsx.CodeMissingDependency
	}
	return errorsx.CodeUnknown
}

func friendlyErrMessage(err error) string {
	if err == nil {
		return ""
	}
	var appErr errorsx.AppError
	if errors.As(err, &appErr) && strings.TrimSpace(appErr.UserMessage) != "" {
		return appErr.UserMessage
	}
	msg := strings.TrimSpace(err.Error())
	runes := []rune(msg)
	if len(runes) > maxErrSnippet {
		return string(runes[:maxErrSnippet]) + "..."
	}
	return msg
}

func newID() string {
	buf := make([]byte, 12)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
