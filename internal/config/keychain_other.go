//go:build !darwin && !windows

package config

func newDefaultKeychainBackend() KeychainBackend {
	return nil
}
