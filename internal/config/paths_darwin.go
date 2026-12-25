//go:build darwin

package config

import (
	"fmt"
	"os"
)

func resolvePaths() (Paths, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return Paths{}, fmt.Errorf("resolve user home dir: %w", err)
	}
	return PathsForPlatform("darwin", home, "", os.Getenv("HF_HOME")), nil
}
