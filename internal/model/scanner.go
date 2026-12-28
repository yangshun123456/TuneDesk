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

// 模型能力分类常量（动态从 config.json 推导，不改 SQLite 表结构）。
const (
	CapabilityLLM = "llm"
	CapabilityVLM = "vlm"
	CapabilityASR = "asr"
	CapabilityTTS = "tts"
)

// ModelCapabilityInfo 描述从本地模型目录 config.json 动态推导的能力分类与 TTS 子变体信息。
type ModelCapabilityInfo struct {
	Capability   string   `json:"capability"`
	TTSModelType string   `json:"tts_model_type"`
	TTSSpeakers  []string `json:"tts_speakers,omitempty"`
}

var vlmModelTypes = map[string]bool{
	"qwen2_vl":               true,
	"qwen2_5_vl":             true,
	"qwen3_vl":               true,
	"llava":                  true,
	"llava_next":             true,
	"llava_onevision":        true,
	"gemma3":                 true,
	"gemma3n":                true,
	"internvl":               true,
	"minicpmv":               true,
	"pixtral":                true,
	"mllama":                 true,
	"paligemma":              true,
	"idefics":                true,
	"idefics2":               true,
	"idefics3":               true,
	"phi3_v":                 true,
	"phi4mm":                 true,
	"smolvlm":                true,
	"molmo":                  true,
	"florence2":              true,
	"janus":                  true,
	"deepseek_vl":            true,
	"vision_encoder_decoder": true,
	"aria":                   true,
	"aya_vision":             true,
	"mistral3":               true,
	"kimi_vl":                true,
}

var vlmArchTokens = []string{
	"vlfor",
	"vision2seq",
	"imagetexttotext",
	"llava",
	"mllama",
	"paligemma",
	"internvl",
	"pixtral",
	"idefics",
	"gemma3forconditionalgeneration",
	"qwen2vl",
	"qwen2_5_vl",
	"qwen3vl",
	"smolvlm",
	"minicpmv",
	"phi3v",
	"molmo",
	"florence2",
	"janus",
	"deepseekvl",
}

var tokenizerCandidateFiles = map[string]struct{}{
	"tokenizer.json":        {},
	"tokenizer.model":       {},
	"tokenizer_config.json": {},
	"vocab.json":            {},
}

// ModelRecord 表示模型库中的一条本地模型记录。
type ModelRecord struct {
	ID           string   `json:"id"`
	RepoID       string   `json:"repo_id"`
	LocalPath    string   `json:"local_path"`
	ModelType    string   `json:"model_type"`
	QuantBits    int      `json:"quant_bits"`
	SizeBytes    int64    `json:"size_bytes"`
	Source       string   `json:"source"`
	Format       string   `json:"format"`
	NativeGGUF   bool     `json:"native_gguf"`
	Capability   string   `json:"capability"`
	TTSModelType string   `json:"tts_model_type"`
	TTSSpeakers  []string `json:"tts_speakers,omitempty"`
	CreatedAt    int64    `json:"created_at"`
}

// ScanSkippedItem 记录扫描 HF 缓存目录时被跳过的原因。
type ScanSkippedItem struct {
	RepoID string `json:"repo_id"`
	Path   string `json:"path"`
	Reason string `json:"reason"`
}

// ScanResult 汇总扫描到的有效模型与被跳过的缓存目录。
type ScanResult struct {
	Models  []ModelRecord     `json:"models"`
	Skipped []ScanSkippedItem `json:"skipped"`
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

// InspectModelCapability 仅依据本地模型目录中的 config.json 动态推导模型能力分类及 TTS 变体/音色列表。
// 遇到缺失、损坏或非对象 JSON 时安全回退为 CapabilityLLM 且不 panic。
func InspectModelCapability(modelDir string) ModelCapabilityInfo {
	fallback := ModelCapabilityInfo{Capability: CapabilityLLM}
	if strings.TrimSpace(modelDir) == "" {
		return fallback
	}
	raw, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return fallback
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return fallback
	}

	var (
		modelType    string
		archs        []string
		ttsModelType string
		speakers     []string
	)
	if rawMT, ok := obj["model_type"]; ok {
		_ = json.Unmarshal(rawMT, &modelType)
	}
	if rawArchs, ok := obj["architectures"]; ok {
		var items []json.RawMessage
		if json.Unmarshal(rawArchs, &items) == nil {
			for _, item := range items {
				var s string
				if json.Unmarshal(item, &s) == nil && strings.TrimSpace(s) != "" {
					archs = append(archs, s)
				}
			}
		}
	}

	mt := strings.ToLower(strings.TrimSpace(modelType))
	if mt == "qwen3_asr" || archListContains(archs, "qwen3asr") {
		return ModelCapabilityInfo{Capability: CapabilityASR}
	}
	if mt == "qwen3_tts" || archListContains(archs, "qwen3tts") {
		if rawTTSType, ok := obj["tts_model_type"]; ok {
			_ = json.Unmarshal(rawTTSType, &ttsModelType)
		}
		if rawTalker, ok := obj["talker_config"]; ok {
			var talker map[string]json.RawMessage
			if json.Unmarshal(rawTalker, &talker) == nil && talker != nil {
				if rawSpk, ok := talker["spk_id"]; ok {
					var spkMap map[string]any
					if json.Unmarshal(rawSpk, &spkMap) == nil && len(spkMap) > 0 {
						for name, val := range spkMap {
							cleanName := strings.TrimSpace(name)
							if cleanName == "" {
								continue
							}
							if _, isNum := val.(float64); isNum {
								speakers = append(speakers, cleanName)
							}
						}
						sort.Strings(speakers)
					}
				}
			}
		}
		return ModelCapabilityInfo{
			Capability:   CapabilityTTS,
			TTSModelType: strings.ToLower(strings.TrimSpace(ttsModelType)),
			TTSSpeakers:  speakers,
		}
	}
	if vlmModelTypes[mt] || strings.HasSuffix(mt, "_vl") {
		return ModelCapabilityInfo{Capability: CapabilityVLM}
	}
	for _, arch := range archs {
		low := strings.ToLower(strings.TrimSpace(arch))
		for _, tok := range vlmArchTokens {
			if strings.Contains(low, tok) {
				return ModelCapabilityInfo{Capability: CapabilityVLM}
			}
		}
	}
	return fallback
}

// IsVLMConfig 仅依据本地模型目录中的 config.json 判断是否为原生识图（VLM）模型。
func IsVLMConfig(modelDir string) bool {
	return InspectModelCapability(modelDir).Capability == CapabilityVLM
}

func archListContains(archs []string, token string) bool {
	for _, arch := range archs {
		if strings.Contains(strings.ToLower(strings.TrimSpace(arch)), token) {
			return true
		}
	}
	return false
}

func isQwenAudioModelType(modelType string) bool {
	mt := strings.ToLower(strings.TrimSpace(modelType))
	return mt == "qwen3_asr" || mt == "qwen3_tts"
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
	return ScanHFCacheDirsWithDetails(dirs).Models
}

// ScanHFCacheDirsWithDetails 扫描多个 HF 缓存根目录，除有效模型列表外同时返回被跳过的目录及原因。
func ScanHFCacheDirsWithDetails(dirs []string) ScanResult {
	var (
		records []ModelRecord
		skipped []ScanSkippedItem
	)
	seenCanonical := make(map[string]struct{})
	seenSkipped := make(map[string]struct{})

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
			repoID := parseRepoIDFromCacheDir(name)
			snapDir, insp, skipReason, ok := pickValidSnapshotWithReason(repoDir)
			if !ok {
				canonRepo := canonicalPath(repoDir)
				if _, dup := seenSkipped[canonRepo]; !dup {
					seenSkipped[canonRepo] = struct{}{}
					absRepo := repoDir
					if abs, absErr := filepath.Abs(repoDir); absErr == nil {
						absRepo = filepath.Clean(abs)
					}
					skipped = append(skipped, ScanSkippedItem{
						RepoID: repoID,
						Path:   absRepo,
						Reason: skipReason,
					})
				}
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

			capInfo := InspectModelCapability(absSnap)
			records = append(records, ModelRecord{
				RepoID:       repoID,
				LocalPath:    absSnap,
				ModelType:    insp.ModelType,
				QuantBits:    insp.QuantBits,
				SizeBytes:    insp.SizeBytes,
				Source:       SourceHFCache,
				Format:       DetectModelFormat(absSnap, repoID),
				NativeGGUF:   insp.NativeGGUF,
				Capability:   capInfo.Capability,
				TTSModelType: capInfo.TTSModelType,
				TTSSpeakers:  capInfo.TTSSpeakers,
			})
		}
	}

	sort.Slice(records, func(i, j int) bool {
		if records[i].RepoID != records[j].RepoID {
			return records[i].RepoID < records[j].RepoID
		}
		return records[i].LocalPath < records[j].LocalPath
	})
	sort.Slice(skipped, func(i, j int) bool {
		if skipped[i].RepoID != skipped[j].RepoID {
			return skipped[i].RepoID < skipped[j].RepoID
		}
		return skipped[i].Path < skipped[j].Path
	})
	return ScanResult{
		Models:  records,
		Skipped: skipped,
	}
}

func parseRepoIDFromCacheDir(dirName string) string {
	rest := strings.TrimPrefix(dirName, "models--")
	return strings.Replace(rest, "--", "/", 1)
}

func pickValidSnapshot(repoDir string) (string, modelInspection, bool) {
	snap, insp, _, ok := pickValidSnapshotWithReason(repoDir)
	return snap, insp, ok
}

func pickValidSnapshotWithReason(repoDir string) (string, modelInspection, string, bool) {
	incompleteHint := ""
	if hasIncompleteBlobs(repoDir) {
		incompleteHint = "；blobs 中仍有 .incomplete 未完成分片"
	}

	snapsRoot := filepath.Join(repoDir, "snapshots")
	entries, err := os.ReadDir(snapsRoot)
	if err != nil {
		return "", modelInspection{}, "缺少 snapshots 目录（可能尚未完成下载或缓存结构不完整）" + incompleteHint, false
	}

	var firstErr string
	// 优先采用 refs/main 指向的有效快照。
	if refData, err := os.ReadFile(filepath.Join(repoDir, "refs", "main")); err == nil {
		refHash := strings.TrimSpace(string(refData))
		if refHash != "" && !strings.ContainsAny(refHash, "/\\") {
			candidate := filepath.Join(snapsRoot, refHash)
			insp, inspErr := inspectModelDir(candidate, false)
			if inspErr == nil {
				return candidate, insp, "", true
			}
			firstErr = inspErr.Error()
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
		insp, inspErr := inspectModelDir(c.path, false)
		if inspErr == nil {
			return c.path, insp, "", true
		}
		if firstErr == "" {
			firstErr = inspErr.Error()
		}
	}
	if firstErr == "" {
		firstErr = "snapshots 下无有效快照目录"
	}
	return "", modelInspection{}, firstErr + incompleteHint, false
}

func hasIncompleteBlobs(repoDir string) bool {
	blobsDir := filepath.Join(repoDir, "blobs")
	entries, err := os.ReadDir(blobsDir)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if strings.HasSuffix(strings.ToLower(entry.Name()), ".incomplete") {
			return true
		}
	}
	return false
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
		hasGGUF        bool
		hasPyTorchBin  bool
		hasONNX        bool
		danglingCount  int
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
				// 悬空或不可访问的符号链接安全跳过，并计数便于透出原因。
				danglingCount++
				continue
			}
			stat, err := os.Stat(resolved)
			if err != nil {
				danglingCount++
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
			if isRoot && strings.HasSuffix(lowerName, ".safetensors") && stat.Size() > 0 {
				hasSafetensors = true
			}
			if strings.HasSuffix(lowerName, ".gguf") && stat.Size() > 0 {
				hasGGUF = true
			}
			if strings.HasSuffix(lowerName, ".bin") && strings.Contains(lowerName, "pytorch_model") && stat.Size() > 0 {
				hasPyTorchBin = true
			}
			if strings.HasSuffix(lowerName, ".onnx") && stat.Size() > 0 {
				hasONNX = true
			}
			if isRoot {
				if _, ok := tokenizerCandidateFiles[lowerName]; ok && stat.Size() > 0 {
					hasTokenizer = true
				}
			}
		}
	}

	walk(dirPath, true)

	formatHint := func() string {
		var hints []string
		if hasGGUF {
			hints = append(hints, "检测到 GGUF（*.gguf）权重文件，本地模型库暂仅识别包含 config.json 与 *.safetensors 的目录")
		} else if hasPyTorchBin {
			hints = append(hints, "检测到 PyTorch .bin（pytorch_model.bin）权重，暂不支持直接入库（需要 *.safetensors）")
		} else if hasONNX {
			hints = append(hints, "检测到 ONNX（*.onnx）权重文件，暂不支持直接入库（需要 *.safetensors）")
		}
		if danglingCount > 0 {
			hints = append(hints, fmt.Sprintf("检测到 %d 个失效/悬空符号链接", danglingCount))
		}
		if len(hints) == 0 {
			return ""
		}
		return "；" + strings.Join(hints, "；")
	}

	if !hasConfig || configPath == "" {
		return modelInspection{}, errors.New("缺少有效的 config.json 文件" + formatHint())
	}
	parsedCfg, err := parseModelConfig(configPath)
	if err != nil {
		return modelInspection{}, err
	}
	if !hasSafetensors {
		return modelInspection{}, errors.New("根目录缺少非空的 *.safetensors 权重文件" + formatHint())
	}
	if requireTokenizer && !hasTokenizer && !isQwenAudioModelType(parsedCfg.ModelType) {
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
