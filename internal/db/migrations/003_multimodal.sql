-- 多模态聊天附件元数据（仅保存相对文件名、MIME 与字节数，不直接存 base64 进数据库）。
ALTER TABLE chat_messages ADD COLUMN attachments_json TEXT;
