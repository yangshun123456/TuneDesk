package server

import (
	"testing"
)

func TestChatStore_CRUDAndCascadeDelete(t *testing.T) {
	database := openTestDB(t)
	svc := NewService(nil, database, nil, nil)

	// 创建会话（空标题应使用默认中文标题）。
	s1, err := svc.CreateSession("", "系统提示词", "model-a")
	if err != nil {
		t.Fatalf("CreateSession s1: %v", err)
	}
	if s1.Title == "" || s1.SystemPrompt != "系统提示词" || s1.ModelLabel != "model-a" {
		t.Fatalf("unexpected s1: %+v", s1)
	}

	s2, err := svc.CreateSession("第二个会话", "", "model-b")
	if err != nil {
		t.Fatalf("CreateSession s2: %v", err)
	}

	sessions, err := svc.ListSessions()
	if err != nil {
		t.Fatalf("ListSessions: %v", err)
	}
	if len(sessions) != 2 {
		t.Fatalf("len(sessions) = %d, want 2", len(sessions))
	}
	if sessions[0].ID != s2.ID {
		t.Fatalf("expected newest session %s first, got %s", s2.ID, sessions[0].ID)
	}

	// 重命名会话。
	if err := svc.RenameSession(s1.ID, "重命名后的会话"); err != nil {
		t.Fatalf("RenameSession: %v", err)
	}
	if err := svc.RenameSession("nonexistent", "x"); err == nil {
		t.Fatal("expected error renaming nonexistent session")
	}
	if err := svc.RenameSession(s1.ID, "   "); err == nil {
		t.Fatal("expected error renaming to empty title")
	}

	// 按序写入并读取消息（同一毫秒内也应保序）。
	m1, err := svc.appendMessage(ChatMessage{
		SessionID:  s1.ID,
		Role:       "user",
		Content:    "问题1",
		ModelLabel: "model-a",
	})
	if err != nil {
		t.Fatalf("appendMessage m1: %v", err)
	}
	m2, err := svc.appendMessage(ChatMessage{
		SessionID:  s1.ID,
		Role:       "assistant",
		Content:    "回答1",
		Reasoning:  "思路1",
		TTFTMs:     120,
		TokPerSec:  35.5,
		ModelLabel: "model-a",
	})
	if err != nil {
		t.Fatalf("appendMessage m2: %v", err)
	}
	m3, err := svc.appendMessage(ChatMessage{
		SessionID:  s1.ID,
		Role:       "user",
		Content:    "问题2",
		ModelLabel: "model-a",
	})
	if err != nil {
		t.Fatalf("appendMessage m3: %v", err)
	}

	msgs, err := svc.ListMessages(s1.ID)
	if err != nil {
		t.Fatalf("ListMessages: %v", err)
	}
	if len(msgs) != 3 {
		t.Fatalf("len(msgs) = %d, want 3", len(msgs))
	}
	if msgs[0].ID != m1.ID || msgs[1].ID != m2.ID || msgs[2].ID != m3.ID {
		t.Fatalf("messages out of order: %+v", msgs)
	}
	if msgs[1].Reasoning != "思路1" || msgs[1].TTFTMs != 120 || msgs[1].TokPerSec != 35.5 {
		t.Fatalf("assistant metadata mismatch: %+v", msgs[1])
	}

	// ClearSession 清空消息但保留会话。
	if err := svc.ClearSession(s1.ID); err != nil {
		t.Fatalf("ClearSession: %v", err)
	}
	msgsAfterClear, err := svc.ListMessages(s1.ID)
	if err != nil {
		t.Fatalf("ListMessages after clear: %v", err)
	}
	if len(msgsAfterClear) != 0 {
		t.Fatalf("expected 0 messages after clear, got %d", len(msgsAfterClear))
	}

	// 再次插入消息后执行级联删除。
	if _, err := svc.appendMessage(ChatMessage{
		SessionID:  s1.ID,
		Role:       "user",
		Content:    "待级联删除",
		ModelLabel: "model-a",
	}); err != nil {
		t.Fatalf("appendMessage before delete: %v", err)
	}
	if err := svc.DeleteSession(s1.ID); err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}
	if err := svc.DeleteSession(s1.ID); err == nil {
		t.Fatal("expected error deleting already deleted session")
	}

	var remain int
	if err := database.SQL().QueryRow(`SELECT COUNT(*) FROM chat_messages WHERE session_id = ?`, s1.ID).Scan(&remain); err != nil {
		t.Fatalf("count remaining messages: %v", err)
	}
	if remain != 0 {
		t.Fatalf("expected cascade delete to remove all messages, remaining = %d", remain)
	}
}
