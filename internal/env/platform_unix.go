//go:build !windows

package env

import "os/exec"

func defaultLlamaPrefixes() []string {
	return append([]string(nil), defaultBrewPrefixes...)
}

func volumeRoot(_ string) string {
	return "/"
}

// HideCmdWindow 在非 Windows 平台为空操作。
func HideCmdWindow(_ *exec.Cmd) {}
