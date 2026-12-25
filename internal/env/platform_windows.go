//go:build windows

package env

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
)

func defaultLlamaPrefixes() []string {
	var prefixes []string
	if localAppData := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); localAppData != "" {
		prefixes = append(prefixes,
			filepath.Join(localAppData, "Microsoft", "WinGet", "Links"),
			filepath.Join(localAppData, "Microsoft", "WinGet", "Packages"),
			filepath.Join(localAppData, "llama.cpp"),
			filepath.Join(localAppData, "Programs", "llama.cpp"),
		)
	}
	if progFiles := strings.TrimSpace(os.Getenv("ProgramFiles")); progFiles != "" {
		prefixes = append(prefixes,
			filepath.Join(progFiles, "llama.cpp"),
			filepath.Join(progFiles, "llama-cpp"),
		)
	}
	if progFilesX86 := strings.TrimSpace(os.Getenv("ProgramFiles(x86)")); progFilesX86 != "" {
		prefixes = append(prefixes,
			filepath.Join(progFilesX86, "llama.cpp"),
		)
	}
	return prefixes
}

func volumeRoot(cur string) string {
	if vol := filepath.VolumeName(cur); vol != "" {
		return vol + string(filepath.Separator)
	}
	if sysDrive := strings.TrimSpace(os.Getenv("SystemDrive")); sysDrive != "" {
		return sysDrive + string(filepath.Separator)
	}
	return string(filepath.Separator)
}

// HideCmdWindow 在 Windows 平台为子进程设置 HideWindow，并保留已有的 SysProcAttr 字段。
func HideCmdWindow(cmd *exec.Cmd) {
	if cmd == nil {
		return
	}
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
		return
	}
	cmd.SysProcAttr.HideWindow = true
}
