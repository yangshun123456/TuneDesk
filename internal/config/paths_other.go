//go:build !darwin && !windows

package config

import (
	"fmt"
	"os"
	"runtime"
)

func resolvePaths() (Paths, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Paths{}, fmt.Errorf("resolve user home dir: %w", err)
	}
	return PathsForPlatform(runtime.GOOS, home, "", os.Getenv("HF_HOME")), nil
}
