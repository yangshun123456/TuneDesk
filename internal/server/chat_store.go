package server

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

const defaultSessionTitle = "新对话"

// ChatSession 描述 chat_sessions 表中的一条对话会话记录。
type ChatSession struct {
	ID           string `json:"id"`
	Title        string `json:"title"`
	SystemPrompt string `json:"system_prompt"`
	ModelLabel   string `json:"model_label"`
	CreatedAt    int64  `json:"created_at"`
	UpdatedAt    int64  `json:"updated_at"`
}

// Citation 描述知识库检索命中的单条引用片段（JSON 字段与 internal/kb.Citation 对齐，避免循环依赖）。
type Citation struct {
	DocID      string  `json:"doc_id"`
	DocName    string  `json:"doc_name"`
	ChunkID    string  `json:"chunk_id"`
	ChunkIndex int     `json:"chunk_index"`
	Content    string  `json:"content"`
	Score      float64 `json:"score"`
	Mode       string  `json:"mode"`
}

// ChatMessage 描述 chat_messages 表中的一条对话消息记录。
type ChatMessage struct {
	ID          string           `json:"id"`
	SessionID   string           `json:"session_id"`
	Role        string           `json:"role"`
	Content     string           `json:"content"`
	Reasoning   string           `json:"reasoning"`
	TTFTMs      int64            `json:"ttft_ms"`
	TokPerSec   float64          `json:"tok_per_sec"`
	ModelLabel  string           `json:"model_label"`
	Citations   []Citation       `json:"citations,omitempty"`
	Attachments []ChatAttachment `json:"attachments,omitempty"`
	CreatedAt   int64            `json:"created_at"`
}

// ListSessions 按最近更新时间倒序返回全部聊天会话。
func (s *Service) ListSessions() ([]ChatSession, error) {
	if s.db == nil {
		return nil, errors.New("数据库未初始化")
	}
	rows, err := s.db.SQL().Query(
		`SELECT id, title, COALESCE(system_prompt, ''), COALESCE(model_label, ''), created_at, updated_at
		 FROM chat_sessions
		 ORDER BY updated_at DESC, rowid DESC`,
	)
	if err != nil {
		return nil, fmt.Errorf("查询聊天会话失败: %w", err)
	}
	defer rows.Close()

	sessions := make([]ChatSession, 0)
	for rows.Next() {
		var item ChatSession
		if err := rows.Scan(&item.ID, &item.Title, &item.SystemPrompt, &item.ModelLabel, &item.CreatedAt, &item.UpdatedAt); err != nil {
			return nil, fmt.Errorf("读取聊天会话失败: %w", err)
		}
		sessions = append(sessions, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历聊天会话失败: %w", err)
	}
	return sessions, nil
}

// CreateSession 创建一条新的聊天会话。
func (s *Service) CreateSession(title, systemPrompt, modelLabel string) (ChatSession, error) {
	if s.db == nil {
		return ChatSession{}, errors.New("数据库未初始化")
	}
	cleanTitle := strings.TrimSpace(title)
	if cleanTitle == "" {
		cleanTitle = defaultSessionTitle
	}
	now := time.Now().UnixMilli()
	sess := ChatSession{
		ID:           newID(),
		Title:        cleanTitle,
		SystemPrompt: strings.TrimSpace(systemPrompt),
		ModelLabel:   strings.TrimSpace(modelLabel),
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	_, err := s.db.SQL().Exec(
		`INSERT INTO chat_sessions (id, title, system_prompt, model_label, created_at, updated_at)
		 VALUES (?, ?, ?, ?, ?, ?)`,
		sess.ID, sess.Title, nullIfEmpty(sess.SystemPrompt), nullIfEmpty(sess.ModelLabel), sess.CreatedAt, sess.UpdatedAt,
	)
	if err != nil {
		return ChatSession{}, fmt.Errorf("创建聊天会话失败: %w", err)
	}
	return sess, nil
}

// RenameSession 更新指定会话的标题与更新时间。
func (s *Service) RenameSession(id, title string) error {
	if s.db == nil {
		return errors.New("数据库未初始化")
	}
	cleanID := strings.TrimSpace(id)
	cleanTitle := strings.TrimSpace(title)
	if cleanID == "" {
		return errors.New("会话 ID 不能为空")
	}
	if cleanTitle == "" {
		return errors.New("会话标题不能为空")
	}
	res, err := s.db.SQL().Exec(
		`UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?`,
		cleanTitle, time.Now().UnixMilli(), cleanID,
	)
	if err != nil {
		return fmt.Errorf("重命名会话失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("检查重命名结果失败: %w", err)
	}
	if affected == 0 {
		return fmt.Errorf("未找到会话记录: %s", cleanID)
	}
	return nil
}

func (s *Service) updateSessionSystemPrompt(id, systemPrompt string) error {
	if s.db == nil {
		return errors.New("数据库未初始化")
	}
	cleanID := strings.TrimSpace(id)
	cleanPrompt := strings.TrimSpace(systemPrompt)
	if cleanID == "" {
		return errors.New("会话 ID 不能为空")
	}
	res, err := s.db.SQL().Exec(
		`UPDATE chat_sessions SET system_prompt = ?, updated_at = ? WHERE id = ?`,
		nullIfEmpty(cleanPrompt), time.Now().UnixMilli(), cleanID,
	)
	if err != nil {
		return fmt.Errorf("更新会话系统提示词失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("检查系统提示词更新结果失败: %w", err)
	}
	if affected == 0 {
		return fmt.Errorf("未找到会话记录: %s", cleanID)
	}
	return nil
}

// DeleteSession 删除指定会话（依托 SQLite 外键 ON DELETE CASCADE 级联清理消息）并同步删除对应图片文件。
func (s *Service) DeleteSession(id string) error {
	if s.db == nil {
		return errors.New("数据库未初始化")
	}
	cleanID := strings.TrimSpace(id)
	if cleanID == "" {
		return errors.New("会话 ID 不能为空")
	}
	imageFiles := s.collectSessionImageFiles(cleanID)
	res, err := s.db.SQL().Exec(`DELETE FROM chat_sessions WHERE id = ?`, cleanID)
	if err != nil {
		return fmt.Errorf("删除会话失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("检查删除结果失败: %w", err)
	}
	if affected == 0 {
		return fmt.Errorf("未找到会话记录: %s", cleanID)
	}
	s.removeChatImageFiles(imageFiles)
	return nil
}

// ListMessages 按时间正序（同一毫秒内按 rowid 保序）返回指定会话的全部消息。
func (s *Service) ListMessages(sessionID string) ([]ChatMessage, error) {
	if s.db == nil {
		return nil, errors.New("数据库未初始化")
	}
	cleanID := strings.TrimSpace(sessionID)
	if cleanID == "" {
		return nil, errors.New("会话 ID 不能为空")
	}
	rows, err := s.db.SQL().Query(
		`SELECT id, session_id, role, content, COALESCE(reasoning, ''), COALESCE(ttft_ms, 0), COALESCE(tok_per_sec, 0), COALESCE(model_label, ''), COALESCE(citations_json, ''), COALESCE(attachments_json, ''), created_at
		 FROM chat_messages
		 WHERE session_id = ?
		 ORDER BY created_at ASC, rowid ASC`,
		cleanID,
	)
	if err != nil {
		return nil, fmt.Errorf("查询聊天消息失败: %w", err)
	}
	defer rows.Close()

	messages := make([]ChatMessage, 0)
	for rows.Next() {
		var m ChatMessage
		var citationsRaw string
		var attachmentsRaw string
		if err := rows.Scan(&m.ID, &m.SessionID, &m.Role, &m.Content, &m.Reasoning, &m.TTFTMs, &m.TokPerSec, &m.ModelLabel, &citationsRaw, &attachmentsRaw, &m.CreatedAt); err != nil {
			return nil, fmt.Errorf("读取聊天消息失败: %w", err)
		}
		if strings.TrimSpace(citationsRaw) != "" {
			var parsed []Citation
			if err := json.Unmarshal([]byte(citationsRaw), &parsed); err == nil && len(parsed) > 0 {
				m.Citations = parsed
			}
		}
		if strings.TrimSpace(attachmentsRaw) != "" {
			var parsedAtt []ChatAttachment
			if err := json.Unmarshal([]byte(attachmentsRaw), &parsedAtt); err == nil && len(parsedAtt) > 0 {
				m.Attachments = parsedAtt
			}
		}
		messages = append(messages, m)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("遍历聊天消息失败: %w", err)
	}
	return messages, nil
}

// ClearSession 清空指定会话下的全部消息，同时保留会话本身并清理落盘图片。
func (s *Service) ClearSession(sessionID string) error {
	if s.db == nil {
		return errors.New("数据库未初始化")
	}
	cleanID := strings.TrimSpace(sessionID)
	if cleanID == "" {
		return errors.New("会话 ID 不能为空")
	}
	imageFiles := s.collectSessionImageFiles(cleanID)
	tx, err := s.db.SQL().Begin()
	if err != nil {
		return fmt.Errorf("开启事务失败: %w", err)
	}
	res, err := tx.Exec(`UPDATE chat_sessions SET updated_at = ? WHERE id = ?`, time.Now().UnixMilli(), cleanID)
	if err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("更新会话时间失败: %w", err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("检查会话存在性失败: %w", err)
	}
	if affected == 0 {
		_ = tx.Rollback()
		return fmt.Errorf("未找到会话记录: %s", cleanID)
	}
	if _, err := tx.Exec(`DELETE FROM chat_messages WHERE session_id = ?`, cleanID); err != nil {
		_ = tx.Rollback()
		return fmt.Errorf("清空会话消息失败: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("提交清空事务失败: %w", err)
	}
	s.removeChatImageFiles(imageFiles)
	return nil
}

func (s *Service) collectSessionImageFiles(sessionID string) []string {
	rows, err := s.db.SQL().Query(
		`SELECT COALESCE(attachments_json, '') FROM chat_messages WHERE session_id = ? AND attachments_json IS NOT NULL AND attachments_json != ''`,
		sessionID,
	)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var names []string
	for rows.Next() {
		var raw string
		if err := rows.Scan(&raw); err != nil || strings.TrimSpace(raw) == "" {
			continue
		}
		var atts []ChatAttachment
		if err := json.Unmarshal([]byte(raw), &atts); err == nil {
			for _, a := range atts {
				if strings.TrimSpace(a.FileName) != "" {
					names = append(names, a.FileName)
				}
			}
		}
	}
	return names
}

func (s *Service) getSession(sessionID string) (ChatSession, error) {
	if s.db == nil {
		return ChatSession{}, errors.New("数据库未初始化")
	}
	var sess ChatSession
	err := s.db.SQL().QueryRow(
		`SELECT id, title, COALESCE(system_prompt, ''), COALESCE(model_label, ''), created_at, updated_at
		 FROM chat_sessions WHERE id = ?`,
		sessionID,
	).Scan(&sess.ID, &sess.Title, &sess.SystemPrompt, &sess.ModelLabel, &sess.CreatedAt, &sess.UpdatedAt)
	if err != nil {
		if errors.Is(err, sql.ErrNoRows) {
			return ChatSession{}, fmt.Errorf("未找到会话记录: %s", sessionID)
		}
		return ChatSession{}, fmt.Errorf("查询会话记录失败: %w", err)
	}
	return sess, nil
}

func (s *Service) appendMessage(msg ChatMessage) (ChatMessage, error) {
	if s.db == nil {
		return ChatMessage{}, errors.New("数据库未初始化")
	}
	if msg.ID == "" {
		msg.ID = newID()
	}
	if msg.CreatedAt == 0 {
		msg.CreatedAt = time.Now().UnixMilli()
	}
	var citationsJSON any
	if len(msg.Citations) > 0 {
		raw, err := json.Marshal(msg.Citations)
		if err != nil {
			return ChatMessage{}, fmt.Errorf("序列化引用来源失败: %w", err)
		}
		citationsJSON = string(raw)
	}
	var attachmentsJSON any
	if len(msg.Attachments) > 0 {
		raw, err := json.Marshal(msg.Attachments)
		if err != nil {
			return ChatMessage{}, fmt.Errorf("序列化图片附件失败: %w", err)
		}
		attachmentsJSON = string(raw)
	}
	tx, err := s.db.SQL().Begin()
	if err != nil {
		return ChatMessage{}, fmt.Errorf("开启消息写入事务失败: %w", err)
	}
	_, err = tx.Exec(
		`INSERT INTO chat_messages (id, session_id, role, content, reasoning, ttft_ms, tok_per_sec, model_label, citations_json, attachments_json, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		msg.ID, msg.SessionID, msg.Role, msg.Content, nullIfEmpty(msg.Reasoning),
		nullableInt64(msg.TTFTMs), nullableFloat64(msg.TokPerSec), nullIfEmpty(msg.ModelLabel), citationsJSON, attachmentsJSON, msg.CreatedAt,
	)
	if err != nil {
		_ = tx.Rollback()
		return ChatMessage{}, fmt.Errorf("保存聊天消息失败: %w", err)
	}
	if _, err := tx.Exec(`UPDATE chat_sessions SET updated_at = ? WHERE id = ?`, msg.CreatedAt, msg.SessionID); err != nil {
		_ = tx.Rollback()
		return ChatMessage{}, fmt.Errorf("更新会话时间失败: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return ChatMessage{}, fmt.Errorf("提交消息写入事务失败: %w", err)
	}
	return msg, nil
}

func nullableInt64(v int64) any {
	if v <= 0 {
		return nil
	}
	return v
}

func nullableFloat64(v float64) any {
	if v <= 0 {
		return nil
	}
	return v
}
