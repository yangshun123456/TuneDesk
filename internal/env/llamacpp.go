package env

import (
	"path/filepath"
	"strings"
)

var defaultBrewPrefixes = []string{"/opt/homebrew", "/usr/local"}

// FindLlamaCPP 按 customDir -> PATH -> brewPrefixes 的优先级探测 llama-quantize 与 convert_hf_to_gguf.py。
func FindLlamaCPP(customDir string, pathEnv string, brewPrefixes []string) (quantizePath, convertScript string) {
	prefixes := brewPrefixes
	if len(prefixes) == 0 {
		prefixes = defaultBrewPrefixes
	}

	// 1. 用户自定义目录优先。
	if dir := strings.TrimSpace(customDir); dir != "" {
		quantizePath = firstExecutable(
			filepath.Join(dir, "llama-quantize"),
			filepath.Join(dir, "bin", "llama-quantize"),
			filepath.Join(dir, "build", "bin", "llama-quantize"),
			filepath.Join(dir, "opt", "llama.cpp", "bin", "llama-quantize"),
		)
		convertScript = firstRegularFile(
			filepath.Join(dir, "convert_hf_to_gguf.py"),
			filepath.Join(dir, "libexec", "convert_hf_to_gguf.py"),
			filepath.Join(dir, "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"),
		)
	}

	// 2. PATH 环境变量。
	if quantizePath == "" || convertScript == "" {
		for _, dir := range filepath.SplitList(pathEnv) {
			trimmed := strings.TrimSpace(dir)
			if trimmed == "" {
				continue
			}
			if quantizePath == "" {
				quantizePath = firstExecutable(filepath.Join(trimmed, "llama-quantize"))
			}
			if convertScript == "" {
				convertScript = firstRegularFile(
					filepath.Join(trimmed, "convert_hf_to_gguf.py"),
					filepath.Join(trimmed, "..", "libexec", "convert_hf_to_gguf.py"),
					filepath.Join(trimmed, "..", "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"),
				)
			}
			if quantizePath != "" && convertScript != "" {
				return quantizePath, convertScript
			}
		}
	}

	// 3. Homebrew 前缀（默认 /opt/homebrew 与 /usr/local）。
	for _, prefix := range prefixes {
		trimmed := strings.TrimSpace(prefix)
		if trimmed == "" {
			continue
		}
		if quantizePath == "" {
			quantizePath = firstExecutable(
				filepath.Join(trimmed, "bin", "llama-quantize"),
				filepath.Join(trimmed, "opt", "llama.cpp", "bin", "llama-quantize"),
			)
		}
		if convertScript == "" {
			convertScript = firstRegularFile(
				filepath.Join(trimmed, "opt", "llama.cpp", "libexec", "convert_hf_to_gguf.py"),
				filepath.Join(trimmed, "libexec", "convert_hf_to_gguf.py"),
				filepath.Join(trimmed, "convert_hf_to_gguf.py"),
				filepath.Join(trimmed, "bin", "convert_hf_to_gguf.py"),
				filepath.Join(trimmed, "opt", "llama.cpp", "bin", "convert_hf_to_gguf.py"),
			)
		}
		if quantizePath != "" && convertScript != "" {
			return quantizePath, convertScript
		}
	}

	return quantizePath, convertScript
}

func firstExecutable(candidates ...string) string {
	for _, cand := range candidates {
		cleaned := filepath.Clean(cand)
		if isExecutableFile(cleaned) {
			return cleaned
		}
	}
	return ""
}

func firstRegularFile(candidates ...string) string {
	for _, cand := range candidates {
		cleaned := filepath.Clean(cand)
		if isRegularFile(cleaned) {
			return cleaned
		}
	}
	return ""
}
