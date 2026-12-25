package env

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

var defaultBrewPrefixes = []string{"/opt/homebrew", "/usr/local"}

// LlamaCPPPaths 记录探测到的 llama.cpp 量化工具、推理服务与 GGUF 转换脚本路径。
type LlamaCPPPaths struct {
	QuantizePath      string `json:"quantize_path"`
	ServerPath        string `json:"server_path"`
	ConvertScriptPath string `json:"convert_script_path"`
}

func (p LlamaCPPPaths) complete() bool {
	return p.QuantizePath != "" && p.ServerPath != "" && p.ConvertScriptPath != ""
}

// FindLlamaCPP 按 customDir -> PATH -> brewPrefixes 的优先级探测 llama-quantize 与 convert_hf_to_gguf.py。
// 保留旧签名以兼容现有调用方与 macOS 测试。
func FindLlamaCPP(customDir string, pathEnv string, brewPrefixes []string) (quantizePath, convertScript string) {
	paths := FindLlamaCPPForOS(runtime.GOOS, customDir, "", pathEnv, brewPrefixes)
	return paths.QuantizePath, paths.ConvertScriptPath
}

// FindLlamaCPPForOS 按 customDir -> ggufToolsDir -> PATH -> extraPrefixes 的优先级跨平台探测 llama-quantize、llama-server 与 convert_hf_to_gguf.py。
func FindLlamaCPPForOS(goos, customDir, ggufToolsDir, pathEnv string, extraPrefixes []string) LlamaCPPPaths {
	quantBin := "llama-quantize"
	serverBin := "llama-server"
	if goos == "windows" {
		quantBin = "llama-quantize.exe"
		serverBin = "llama-server.exe"
	}
	const convertName = "convert_hf_to_gguf.py"

	var out LlamaCPPPaths

	// 1. 用户自定义目录优先。
	searchDirLayoutForOS(goos, &out, customDir, quantBin, serverBin, convertName)
	if out.complete() {
		return out
	}

	// 2. 应用托管的 runtime/gguf-tools 目录。
	searchDirLayoutForOS(goos, &out, ggufToolsDir, quantBin, serverBin, convertName)
	if out.complete() {
		return out
	}

	// 3. PATH 环境变量。
	for _, dir := range splitPathListForOS(goos, pathEnv) {
		trimmed := strings.TrimSpace(dir)
		if trimmed == "" {
			continue
		}
		if out.QuantizePath == "" {
			out.QuantizePath = firstExecutableForOS(goos, filepath.Join(trimmed, quantBin))
		}
		if out.ServerPath == "" {
			out.ServerPath = firstExecutableForOS(goos, filepath.Join(trimmed, serverBin))
		}
		if out.ConvertScriptPath == "" {
			out.ConvertScriptPath = firstRegularFile(
				filepath.Join(trimmed, convertName),
				filepath.Join(trimmed, "..", "libexec", convertName),
				filepath.Join(trimmed, "..", "opt", "llama.cpp", "libexec", convertName),
			)
		}
		if out.complete() {
			return out
		}
	}

	// 4. 平台默认前缀（macOS Homebrew 或 Windows WinGet / Program Files / LocalAppData）。
	prefixes := extraPrefixes
	if len(prefixes) == 0 {
		prefixes = defaultLlamaPrefixesForOS(goos)
	}
	for _, prefix := range prefixes {
		trimmed := strings.TrimSpace(prefix)
		if trimmed == "" {
			continue
		}
		if goos == "windows" {
			searchDirLayoutForOS(goos, &out, trimmed, quantBin, serverBin, convertName)
			if out.ConvertScriptPath == "" {
				out.ConvertScriptPath = firstRegularFile(
					filepath.Join(trimmed, "bin", convertName),
					filepath.Join(trimmed, "opt", "llama.cpp", "bin", convertName),
				)
			}
			// WinGet Packages 目录下包名带哈希后缀，仅向下扫描一层匹配 llama 的子目录。
			if !out.complete() && strings.EqualFold(filepath.Base(trimmed), "Packages") {
				if entries, err := os.ReadDir(trimmed); err == nil {
					for _, entry := range entries {
						if !entry.IsDir() || !strings.Contains(strings.ToLower(entry.Name()), "llama") {
							continue
						}
						subDir := filepath.Join(trimmed, entry.Name())
						searchDirLayoutForOS(goos, &out, subDir, quantBin, serverBin, convertName)
						if out.complete() {
							return out
						}
					}
				}
			}
		} else {
			if out.QuantizePath == "" {
				out.QuantizePath = firstExecutableForOS(goos,
					filepath.Join(trimmed, "bin", quantBin),
					filepath.Join(trimmed, "opt", "llama.cpp", "bin", quantBin),
				)
			}
			if out.ServerPath == "" {
				out.ServerPath = firstExecutableForOS(goos,
					filepath.Join(trimmed, "bin", serverBin),
					filepath.Join(trimmed, "opt", "llama.cpp", "bin", serverBin),
				)
			}
			if out.ConvertScriptPath == "" {
				out.ConvertScriptPath = firstRegularFile(
					filepath.Join(trimmed, "opt", "llama.cpp", "libexec", convertName),
					filepath.Join(trimmed, "libexec", convertName),
					filepath.Join(trimmed, convertName),
					filepath.Join(trimmed, "bin", convertName),
					filepath.Join(trimmed, "opt", "llama.cpp", "bin", convertName),
				)
			}
		}
		if out.complete() {
			return out
		}
	}

	return out
}

func searchDirLayoutForOS(goos string, out *LlamaCPPPaths, dir, quantBin, serverBin, convertName string) {
	trimmed := strings.TrimSpace(dir)
	if trimmed == "" {
		return
	}
	if out.QuantizePath == "" {
		out.QuantizePath = firstExecutableForOS(goos,
			filepath.Join(trimmed, quantBin),
			filepath.Join(trimmed, "bin", quantBin),
			filepath.Join(trimmed, "build", "bin", quantBin),
			filepath.Join(trimmed, "opt", "llama.cpp", "bin", quantBin),
		)
	}
	if out.ServerPath == "" {
		out.ServerPath = firstExecutableForOS(goos,
			filepath.Join(trimmed, serverBin),
			filepath.Join(trimmed, "bin", serverBin),
			filepath.Join(trimmed, "build", "bin", serverBin),
			filepath.Join(trimmed, "opt", "llama.cpp", "bin", serverBin),
		)
	}
	if out.ConvertScriptPath == "" {
		out.ConvertScriptPath = firstRegularFile(
			filepath.Join(trimmed, convertName),
			filepath.Join(trimmed, "libexec", convertName),
			filepath.Join(trimmed, "opt", "llama.cpp", "libexec", convertName),
		)
	}
}

func defaultLlamaPrefixesForOS(goos string) []string {
	if goos == runtime.GOOS {
		return defaultLlamaPrefixes()
	}
	if goos == "windows" {
		return nil
	}
	return append([]string(nil), defaultBrewPrefixes...)
}

func splitPathListForOS(goos, pathEnv string) []string {
	if pathEnv == "" {
		return nil
	}
	if goos == runtime.GOOS {
		return filepath.SplitList(pathEnv)
	}
	if goos == "windows" {
		return strings.Split(pathEnv, ";")
	}
	return strings.Split(pathEnv, ":")
}

func firstExecutableForOS(goos string, candidates ...string) string {
	for _, cand := range candidates {
		cleaned := filepath.Clean(cand)
		if IsExecutableFileForOS(goos, cleaned) {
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
