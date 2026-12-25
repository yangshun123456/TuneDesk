package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const (
	// TokenSourceKeychain 表示 Token 来自系统凭据存储（macOS Keychain / Windows Credential Manager）。
	TokenSourceKeychain = "keychain"
	// TokenSourceFile 表示 Token 来自 0600 权限的回退 JSON 文件。
	TokenSourceFile = "file"

	defaultKeychainService = "mlx-workbench.hf-token"
	defaultKeychainAccount = "default"
	fallbackTokenFileName  = "hf_token.json"
)

// ErrTokenNotFound 表示系统凭据存储中不存在目标条目。
var ErrTokenNotFound = errors.New("token not found")

// KeychainBackend 抽象底层系统钥匙串/凭据管理器操作，便于测试注入而不触碰用户真实凭据。
type KeychainBackend interface {
	Get(service, account string) (string, error)
	Set(service, account, value string) error
	Delete(service, account string) error
}

// TokenStore 管理 Hugging Face Token，优先使用系统凭据存储，失败或不可用时退回 0600 权限 JSON 文件。
type TokenStore struct {
	filePath string
	service  string
	account  string
	keychain KeychainBackend
}

type tokenFilePayload struct {
	HFToken string `json:"hf_token"`
}

// NewTokenStore 创建默认 TokenStore（使用当前平台凭据后端 + 应用支持目录回退文件）。
func NewTokenStore(appSupportDir string) TokenStore {
	return TokenStore{
		filePath: filepath.Join(appSupportDir, fallbackTokenFileName),
		service:  defaultKeychainService,
		account:  defaultKeychainAccount,
		keychain: newDefaultKeychainBackend(),
	}
}

// NewTokenStoreWithBackend 创建可注入 Keychain 后端的 TokenStore（传 nil 时仅使用文件回退）。
func NewTokenStoreWithBackend(fallbackPath string, backend KeychainBackend) TokenStore {
	return TokenStore{
		filePath: fallbackPath,
		service:  defaultKeychainService,
		account:  defaultKeychainAccount,
		keychain: backend,
	}
}

// GetHFToken 读取 HF Token（优先系统凭据存储，不存在或不可用时检查回退文件）。
func (t TokenStore) GetHFToken() (string, error) {
	token, _, err := t.GetHFTokenWithSource()
	return token, err
}

// GetHFTokenWithSource 读取 HF Token 并返回来源标识（"keychain"、"file" 或未配置时 ""）。
func (t TokenStore) GetHFTokenWithSource() (string, string, error) {
	if t.keychain != nil {
		token, err := t.keychain.Get(t.service, t.account)
		if err == nil && strings.TrimSpace(token) != "" {
			return strings.TrimSpace(token), TokenSourceKeychain, nil
		}
	}

	data, err := os.ReadFile(t.filePath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", "", nil
		}
		return "", "", fmt.Errorf("read fallback token file: %w", err)
	}
	var payload tokenFilePayload
	if err := json.Unmarshal(data, &payload); err != nil {
		return "", "", fmt.Errorf("parse fallback token file: %w", err)
	}
	tok := strings.TrimSpace(payload.HFToken)
	if tok == "" {
		return "", "", nil
	}
	return tok, TokenSourceFile, nil
}

// SetHFToken 保存 HF Token（优先写入系统凭据存储，失败时原子写入 0600 文件）。
func (t TokenStore) SetHFToken(token string) error {
	_, err := t.SetHFTokenWithSource(token)
	return err
}

// SetHFTokenWithSource 保存 HF Token 并返回实际存储来源（"keychain"、"file" 或清空时 ""）。
func (t TokenStore) SetHFTokenWithSource(token string) (string, error) {
	trimmed := strings.TrimSpace(token)
	if trimmed == "" {
		return "", t.DeleteHFToken()
	}
	if strings.ContainsAny(trimmed, "\r\n") {
		return "", errors.New("hf token must not contain newlines")
	}

	if t.keychain != nil {
		if err := t.keychain.Set(t.service, t.account, trimmed); err == nil {
			_ = os.Remove(t.filePath)
			return TokenSourceKeychain, nil
		}
	}

	payload, err := json.Marshal(tokenFilePayload{HFToken: trimmed})
	if err != nil {
		return "", fmt.Errorf("marshal fallback token: %w", err)
	}
	payload = append(payload, '\n')
	if err := writeFileAtomic(t.filePath, payload, 0o600); err != nil {
		return "", fmt.Errorf("write fallback token file: %w", err)
	}
	return TokenSourceFile, nil
}

// DeleteHFToken 同时清理系统凭据存储与回退文件中的 HF Token，并透传实际删除错误。
func (t TokenStore) DeleteHFToken() error {
	var errs []error
	if t.keychain != nil {
		if err := t.keychain.Delete(t.service, t.account); err != nil && !errors.Is(err, ErrTokenNotFound) {
			errs = append(errs, fmt.Errorf("delete keychain token: %w", err))
		}
	}
	if err := os.Remove(t.filePath); err != nil && !errors.Is(err, os.ErrNotExist) {
		errs = append(errs, fmt.Errorf("remove fallback token file: %w", err))
	}
	return errors.Join(errs...)
}
