package config

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const (
	// TokenSourceKeychain 表示 Token 来自 macOS Keychain。
	TokenSourceKeychain = "keychain"
	// TokenSourceFile 表示 Token 来自 0600 权限的回退 JSON 文件。
	TokenSourceFile = "file"

	defaultKeychainService = "mlx-workbench.hf-token"
	defaultKeychainAccount = "default"
	fallbackTokenFileName  = "hf_token.json"
	keychainTimeout        = 5 * time.Second
)

// ErrTokenNotFound 表示 Keychain 中不存在目标条目。
var ErrTokenNotFound = errors.New("token not found")

// KeychainBackend 抽象底层系统钥匙串操作，便于测试注入而不触碰用户真实 Keychain。
type KeychainBackend interface {
	Get(service, account string) (string, error)
	Set(service, account, value string) error
	Delete(service, account string) error
}

// TokenStore 管理 Hugging Face Token，优先使用 macOS Keychain，失败时退回 0600 权限 JSON 文件。
type TokenStore struct {
	filePath string
	service  string
	account  string
	keychain KeychainBackend
}

type tokenFilePayload struct {
	HFToken string `json:"hf_token"`
}

// NewTokenStore 创建默认 TokenStore（使用 macOS security CLI + 应用支持目录回退文件）。
func NewTokenStore(appSupportDir string) TokenStore {
	return TokenStore{
		filePath: filepath.Join(appSupportDir, fallbackTokenFileName),
		service:  defaultKeychainService,
		account:  defaultKeychainAccount,
		keychain: macOSKeychainBackend{},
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

// GetHFToken 读取 HF Token（优先 Keychain，不存在或不可用时检查回退文件）。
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

// SetHFToken 保存 HF Token（优先写入 Keychain，失败时原子写入 0600 文件）。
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

// DeleteHFToken 同时清理 Keychain 与回退文件中的 HF Token，并透传实际删除错误。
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

type macOSKeychainBackend struct{}

func (macOSKeychainBackend) Get(service, account string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), keychainTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "security", "find-generic-password", "-s", service, "-a", account, "-w")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return "", fmt.Errorf("security find-generic-password timeout: %w", ctx.Err())
		}
		if isKeychainItemNotFound(err, stderr.String()) {
			return "", ErrTokenNotFound
		}
		return "", fmt.Errorf("security find-generic-password: %w (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(stdout.String()), nil
}

func (macOSKeychainBackend) Set(service, account, value string) error {
	ctx, cancel := context.WithTimeout(context.Background(), keychainTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "security", "add-generic-password", "-U", "-s", service, "-a", account, "-w", value)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("security add-generic-password timeout: %w", ctx.Err())
		}
		return fmt.Errorf("security add-generic-password: %w (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

func (macOSKeychainBackend) Delete(service, account string) error {
	ctx, cancel := context.WithTimeout(context.Background(), keychainTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "security", "delete-generic-password", "-s", service, "-a", account)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("security delete-generic-password timeout: %w", ctx.Err())
		}
		if isKeychainItemNotFound(err, stderr.String()) {
			return nil
		}
		return fmt.Errorf("security delete-generic-password: %w (%s)", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}

func isKeychainItemNotFound(err error, stderr string) bool {
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) && exitErr.ExitCode() == 44 {
		return true
	}
	return strings.Contains(strings.ToLower(stderr), "could not be found")
}
