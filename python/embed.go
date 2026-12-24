package python

import (
	"crypto/sha256"
	"embed"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
)

//go:embed *.py
var scriptsFS embed.FS

// SyncScripts 按 SHA-256 比对将内嵌 Python 辅助脚本同步到 destDir。
// 文件内容一致时跳过写入；缺失或不一致时通过临时文件原子替换（权限 0644）。
func SyncScripts(destDir string) error {
	if destDir == "" {
		return errors.New("脚本同步目标目录不能为空")
	}
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return fmt.Errorf("创建脚本目录失败: %w", err)
	}

	entries, err := fs.ReadDir(scriptsFS, ".")
	if err != nil {
		return fmt.Errorf("读取内嵌脚本目录失败: %w", err)
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		want, err := scriptsFS.ReadFile(name)
		if err != nil {
			return fmt.Errorf("读取内嵌脚本 %s 失败: %w", name, err)
		}
		wantSum := sha256.Sum256(want)
		target := filepath.Join(destDir, name)

		if got, err := os.ReadFile(target); err == nil && sha256.Sum256(got) == wantSum {
			continue
		}

		if err := writeFileAtomic(destDir, name, target, want); err != nil {
			return fmt.Errorf("写入脚本 %s 失败: %w", name, err)
		}
	}
	return nil
}

func writeFileAtomic(dir, name, target string, data []byte) error {
	tmp, err := os.CreateTemp(dir, "."+name+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, target); err != nil {
		return err
	}
	cleanup = false
	return nil
}
