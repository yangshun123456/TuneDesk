package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// 模型来源标识常量。
const (
	SourceHFCache   = "hf_cache"
	SourceManual    = "manual"
	SourceConverted = "converted"
	SourceFused     = "fused"
)

// 模型权重格式常量。
const (
	FormatMLX = "mlx"
	FormatHF  = "hf"
)

var tokenizerCandidateFiles = map[string]struct{}{
	"tokenizer.json":        {},
	"tokenizer.model":       {},
	"tokenizer_config.json": {},
	"vocab.json":            {},
}

// ModelRecord 表示模型库中的一条本地模型记录。
type ModelRecord struct {
	ID         string `json:"id"`
	RepoID     string `json:"repo_id"`
	LocalPath  string `json:"local_path"`
	ModelType  string `json:"model_type"`
	QuantBits  int    `json:"quant_bits"`
	SizeBytes  int64  `json:"size_bytes"`
	Source     string `json:"source"`
	Format     string `json:"format"`
	NativeGGUF bool   `json:"native_gguf"`
	CreatedAt  int64  `json:"created_at"`
}

type modelInspection struct {
	ModelType  string
	QuantBits  int
	SizeBytes  int64
	NativeGGUF bool
}

type rawModelConfig struct {
	ModelType          string `json:"model_type"`
	Quantization       *quantBlock
	QuantizationConfig *quantBlock
}

type quantBlock struct {
	Bits        int    `json:"bits"`
	GroupSize   int    `json:"group_size"`
	QuantMethod string `json:"quant_method"`
}

// DetectModelFormat 根据仓库前缀与本地 config.json 特征动态判定模型格式（"mlx" 或 "hf"）。
// mlx-community/ 仓库前缀、config.json 含 MLX quantization（bits/group_size）或 mlx 标记时返回 "mlx"，其余返回 "hf"。
func DetectModelFormat(localPath, repoID string) string {
	if strings.HasPrefix(strings.ToLower(strings.TrimSpace(repoID)), "mlx-community/") {
		return FormatMLX
	}
	trimmedPath := strings.TrimSpace(localPath)
	if trimmedPath == "" {
		return FormatHF
	}
	data, err := os.ReadFile(filepath.Join(trimmedPath, "config.json"))
	if err != nil {
		return FormatHF
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil || obj == nil {
		return FormatHF
	}
	if raw, ok := obj["mlx"]; ok {
		s := strings.ToLower(strings.TrimSpace(string(raw)))
		if s != "" && s != "null" && s != "false" {
			return FormatMLX
		}
	}
	if raw, ok := obj["quantization"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil && (q.Bits > 0 || q.GroupSize > 0) {
			return FormatMLX
		}
	}
	if raw, ok := obj["quantization_config"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil && strings.Contains(strings.ToLower(q.QuantMethod), "mlx") {
			return FormatMLX
		}
	}
	return FormatHF
}

// ScanHFCacheDirs 扫描多个 HF 缓存根目录（models--org--name/snapshots/<hash>/），
// 安全解引用符号链接、跳过悬空链接与残缺目录，并按唯一物理文件统计 SizeBytes。
func ScanHFCacheDirs(dirs []string) []ModelRecord {
	var records []ModelRecord
	seenCanonical := make(map[string]struct{})

	for _, rawDir := range dirs {
		root := strings.TrimSpace(rawDir)
		if root == "" {
			continue
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			name := entry.Name()
			if !strings.HasPrefix(name, "models--") {
				continue
			}
			repoDir := filepath.Join(root, name)
			info, err := os.Stat(repoDir)
			if err != nil || !info.IsDir() {
				continue
			}
			snapDir, insp, ok := pickValidSnapshot(repoDir)
			if !ok {
				continue
			}
			absSnap, err := filepath.Abs(snapDir)
			if err != nil {
				continue
			}
			absSnap = filepath.Clean(absSnap)
			canon := canonicalPath(absSnap)
			if _, dup := seenCanonical[canon]; dup {
				continue
			}
			seenCanonical[canon] = struct{}{}

			repoID := parseRepoIDFromCacheDir(name)
			records = append(records, ModelRecord{
				RepoID:     repoID,
				LocalPath:  absSnap,
				ModelType:  insp.ModelType,
				QuantBits:  insp.QuantBits,
				SizeBytes:  insp.SizeBytes,
				Source:     SourceHFCache,
				Format:     DetectModelFormat(absSnap, repoID),
				NativeGGUF: insp.NativeGGUF,
			})
		}
	}

	sort.Slice(records, func(i, j int) bool {
		if records[i].RepoID != records[j].RepoID {
			return records[i].RepoID < records[j].RepoID
		}
		return records[i].LocalPath < records[j].LocalPath
	})
	return records
}

func parseRepoIDFromCacheDir(dirName string) string {
	rest := strings.TrimPrefix(dirName, "models--")
	return strings.Replace(rest, "--", "/", 1)
}

func pickValidSnapshot(repoDir string) (string, modelInspection, bool) {
	snapsRoot := filepath.Join(repoDir, "snapshots")
	entries, err := os.ReadDir(snapsRoot)
	if err != nil {
		return "", modelInspection{}, false
	}

	// 优先采用 refs/main 指向的有效快照。
	if refData, err := os.ReadFile(filepath.Join(repoDir, "refs", "main")); err == nil {
		refHash := strings.TrimSpace(string(refData))
		if refHash != "" && !strings.ContainsAny(refHash, "/\\") {
			candidate := filepath.Join(snapsRoot, refHash)
			if insp, err := inspectModelDir(candidate, false); err == nil {
				return candidate, insp, true
			}
		}
	}

	type snapCandidate struct {
		path    string
		name    string
		modTime int64
	}
	var candidates []snapCandidate
	for _, entry := range entries {
		p := filepath.Join(snapsRoot, entry.Name())
		fi, err := os.Stat(p)
		if err != nil || !fi.IsDir() {
			continue
		}
		candidates = append(candidates, snapCandidate{
			path:    p,
			name:    entry.Name(),
			modTime: fi.ModTime().UnixNano(),
		})
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].modTime != candidates[j].modTime {
			return candidates[i].modTime > candidates[j].modTime
		}
		return candidates[i].name > candidates[j].name
	})

	for _, c := range candidates {
		if insp, err := inspectModelDir(c.path, false); err == nil {
			return c.path, insp, true
		}
	}
	return "", modelInspection{}, false
}

// inspectModelDir 校验模型目录完整性、安全解引用符号链接并提取元数据。
// requireTokenizer 为 true 时额外要求存在至少一个 tokenizer 相关文件（用于手动导入校验）。
func inspectModelDir(dirPath string, requireTokenizer bool) (modelInspection, error) {
	fi, err := os.Stat(dirPath)
	if err != nil {
		return modelInspection{}, fmt.Errorf("模型目录不可访问: %w", err)
	}
	if !fi.IsDir() {
		return modelInspection{}, errors.New("所选路径不是目录")
	}

	visitedDirs := make(map[string]struct{})
	seenFiles := make(map[string]struct{})
	var (
		hasConfig      bool
		configPath     string
		hasSafetensors bool
		hasTokenizer   bool
		totalSize      int64
	)

	var walk func(curDir string, isRoot bool)
	walk = func(curDir string, isRoot bool) {
		canonDir := canonicalPath(curDir)
		if _, visited := visitedDirs[canonDir]; visited {
			return
		}
		visitedDirs[canonDir] = struct{}{}

		entries, err := os.ReadDir(curDir)
		if err != nil {
			return
		}
		for _, entry := range entries {
			entryPath := filepath.Join(curDir, entry.Name())
			resolved, err := filepath.EvalSymlinks(entryPath)
			if err != nil {
				// 悬空或不可访问的符号链接安全跳过，避免崩溃。
				continue
			}
			stat, err := os.Stat(resolved)
			if err != nil {
				continue
			}
			if stat.IsDir() {
				walk(resolved, false)
				continue
			}
			if !stat.Mode().IsRegular() {
				continue
			}

			canonFile := canonicalPath(resolved)
			if _, seen := seenFiles[canonFile]; !seen {
				seenFiles[canonFile] = struct{}{}
				totalSize += stat.Size()
			}

			lowerName := strings.ToLower(entry.Name())
			if isRoot && lowerName == "config.json" {
				hasConfig = true
				configPath = resolved
			}
			if strings.HasSuffix(lowerName, ".safetensors") && stat.Size() > 0 {
				hasSafetensors = true
			}
			if isRoot {
				if _, ok := tokenizerCandidateFiles[lowerName]; ok && stat.Size() > 0 {
					hasTokenizer = true
				}
			}
		}
	}

	walk(dirPath, true)

	if !hasConfig || configPath == "" {
		return modelInspection{}, errors.New("缺少有效的 config.json 文件")
	}
	parsedCfg, err := parseModelConfig(configPath)
	if err != nil {
		return modelInspection{}, err
	}
	if !hasSafetensors {
		return modelInspection{}, errors.New("缺少非空的 *.safetensors 权重文件")
	}
	if requireTokenizer && !hasTokenizer {
		return modelInspection{}, errors.New("缺少 tokenizer 文件（tokenizer.json / tokenizer.model / tokenizer_config.json / vocab.json）")
	}

	quantBits := 0
	if parsedCfg.Quantization != nil && parsedCfg.Quantization.Bits > 0 {
		quantBits = parsedCfg.Quantization.Bits
	} else if parsedCfg.QuantizationConfig != nil && parsedCfg.QuantizationConfig.Bits > 0 {
		quantBits = parsedCfg.QuantizationConfig.Bits
	}

	modelType := strings.TrimSpace(parsedCfg.ModelType)
	return modelInspection{
		ModelType:  modelType,
		QuantBits:  quantBits,
		SizeBytes:  totalSize,
		NativeGGUF: IsNativeGGUFModelType(modelType),
	}, nil
}

func parseModelConfig(path string) (rawModelConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return rawModelConfig{}, fmt.Errorf("读取 config.json 失败: %w", err)
	}
	// 先确保顶层是 JSON 对象，排除数组/原始值。
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil || obj == nil {
		return rawModelConfig{}, errors.New("config.json 不是有效的 JSON 对象")
	}

	var cfg rawModelConfig
	if raw, ok := obj["model_type"]; ok {
		_ = json.Unmarshal(raw, &cfg.ModelType)
	}
	if raw, ok := obj["quantization"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil {
			cfg.Quantization = &q
		}
	}
	if raw, ok := obj["quantization_config"]; ok {
		var q quantBlock
		if json.Unmarshal(raw, &q) == nil {
			cfg.QuantizationConfig = &q
		}
	}
	return cfg, nil
}

func canonicalPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = filepath.Clean(p)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return filepath.Clean(resolved)
	}
	return filepath.Clean(abs)
}
