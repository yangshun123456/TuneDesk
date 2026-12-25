package train

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"

	"mlx-workbench/internal/errorsx"
)

const (
	// ModeLoRA 表示标准 LoRA 微调模式。
	ModeLoRA = "lora"
	// ModeDoRA 表示 DoRA 微调模式。
	ModeDoRA = "dora"
	// ModeQLoRA 表示在量化底座上执行的 LoRA 微调模式（YAML 中映射为 fine_tune_type: lora）。
	ModeQLoRA = "qlora"

	// PresetConservative 保守档预设：优先保证显存稳定，适合长文本或同时开其他应用。
	PresetConservative = "conservative"
	// PresetBalanced 均衡档预设：在效果与统一内存占用间取得平衡。
	PresetBalanced = "balanced"
	// PresetQuality 质量档预设：更高的可训练层数与秩，适合追求微调效果。
	PresetQuality = "quality"

	// MemLevelOK 表示预计峰值内存处于安全范围（< 75%）。
	MemLevelOK = "ok"
	// MemLevelWarn 表示预计峰值内存偏高（75% ~ 90%）。
	MemLevelWarn = "warn"
	// MemLevelDanger 表示预计峰值内存存在 OOM 风险（>= 90%）。
	MemLevelDanger = "danger"

	gibBytes = 1024.0 * 1024.0 * 1024.0
)

// RunConfig 描述一次 LoRA/DoRA/QLoRA 微调任务的完整超参数与可选分叉续训信息。
type RunConfig struct {
	Name             string  `json:"name"`
	BaseModelID      string  `json:"base_model_id"`
	DatasetID        string  `json:"dataset_id"`
	Mode             string  `json:"mode"`
	Iters            int     `json:"iters"`
	BatchSize        int     `json:"batch_size"`
	LearningRate     float64 `json:"learning_rate"`
	MaxSeqLength     int     `json:"max_seq_length"`
	NumLayers        int     `json:"num_layers"`
	LoRARank         int     `json:"lora_rank"`
	LoRAScale        float64 `json:"lora_scale"`
	LoRADropout      float64 `json:"lora_dropout"`
	GradCheckpoint   bool    `json:"grad_checkpoint"`
	MaskPrompt       bool    `json:"mask_prompt"`
	StepsPerReport   int     `json:"steps_per_report"`
	StepsPerEval     int     `json:"steps_per_eval"`
	SaveEvery        int     `json:"save_every"`
	ValBatches       int     `json:"val_batches"`
	Seed             int     `json:"seed"`
	ParentRunID      string  `json:"parent_run_id"`
	ParentCheckpoint string  `json:"parent_checkpoint"`
	Provider         string  `json:"provider"`
	DType            string  `json:"dtype"`
}

// MemoryEstimate 表示统一内存峰值估算区间、占比、风险等级及中文调优建议。
type MemoryEstimate struct {
	MinGB      float64 `json:"min_gb"`
	MaxGB      float64 `json:"max_gb"`
	UsageRatio float64 `json:"usage_ratio"`
	Level      string  `json:"level"`
	Advice     string  `json:"advice"`
}

type yamlFloat float64

func (f yamlFloat) MarshalYAML() (any, error) {
	return &yaml.Node{
		Kind:  yaml.ScalarNode,
		Tag:   "!!float",
		Value: formatYAMLFloat(float64(f)),
	}, nil
}

func formatYAMLFloat(v float64) string {
	if math.Abs(v) > 0 && (math.Abs(v) < 1e-9 || math.Abs(v) >= 1e9) {
		s := strconv.FormatFloat(v, 'e', -1, 64)
		if idx := strings.IndexByte(s, 'e'); idx > 0 && !strings.Contains(s[:idx], ".") {
			s = s[:idx] + ".0" + s[idx:]
		}
		return s
	}
	s := strconv.FormatFloat(v, 'f', -1, 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}

type loraParametersYAML struct {
	Rank    int       `yaml:"rank"`
	Scale   yamlFloat `yaml:"scale"`
	Dropout yamlFloat `yaml:"dropout"`
}

type mlxLoraConfigYAML struct {
	Model             string             `yaml:"model"`
	Data              string             `yaml:"data"`
	Train             bool               `yaml:"train"`
	FineTuneType      string             `yaml:"fine_tune_type"`
	Iters             int                `yaml:"iters"`
	BatchSize         int                `yaml:"batch_size"`
	LearningRate      yamlFloat          `yaml:"learning_rate"`
	MaxSeqLength      int                `yaml:"max_seq_length"`
	NumLayers         int                `yaml:"num_layers"`
	LoRAParameters    loraParametersYAML `yaml:"lora_parameters"`
	GradCheckpoint    bool               `yaml:"grad_checkpoint"`
	MaskPrompt        bool               `yaml:"mask_prompt"`
	StepsPerReport    int                `yaml:"steps_per_report"`
	StepsPerEval      int                `yaml:"steps_per_eval"`
	SaveEvery         int                `yaml:"save_every"`
	ValBatches        int                `yaml:"val_batches"`
	Seed              int                `yaml:"seed"`
	AdapterPath       string             `yaml:"adapter_path"`
	ResumeAdapterFile string             `yaml:"resume_adapter_file,omitempty"`
}

// RecommendPreset 根据预设档位、总统一内存、量化位宽、模型体积及训练集条数生成推荐训练参数。
// preset 支持 "conservative" / "balanced" / "quality"（其它值默认按 "balanced" 处理）。
func RecommendPreset(preset string, totalMemGB float64, quantBits int, modelSizeBytes int64, trainCount int) RunConfig {
	_ = modelSizeBytes // 保留参数签名以供后续按精确权重规模细化策略。

	normalizedPreset := strings.ToLower(strings.TrimSpace(preset))
	switch normalizedPreset {
	case PresetConservative, PresetBalanced, PresetQuality:
	default:
		normalizedPreset = PresetBalanced
	}

	if totalMemGB <= 0 {
		totalMemGB = 16
	}

	mode := ModeLoRA
	if quantBits > 0 && quantBits <= 8 {
		mode = ModeQLoRA
	}

	cfg := RunConfig{
		Mode:           mode,
		LoRADropout:    0.05,
		GradCheckpoint: true,
		MaskPrompt:     true,
		ValBatches:     25,
		Seed:           42,
	}

	var epochs float64
	var fallbackIters int

	switch {
	case totalMemGB <= 10:
		// 8 GB 档位：严格控制序列长度与可训练层数。
		switch normalizedPreset {
		case PresetConservative:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 512, 4
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 4, 8.0, 1e-5
			epochs, fallbackIters = 1.0, 150
		case PresetQuality:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 1024, 12
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1.5e-5
			epochs, fallbackIters = 3.0, 450
		default:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 512, 8
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1e-5
			epochs, fallbackIters = 2.0, 300
		}
	case totalMemGB <= 20:
		// 16 GB 档位：balanced 在 7B 4bit 模型下预计峰值约 70%（ok），开启梯度检查点。
		switch normalizedPreset {
		case PresetConservative:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 1024, 8
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1e-5
			epochs, fallbackIters = 1.0, 200
		case PresetQuality:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 2048, 24
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 16, 32.0, 2e-5
			epochs, fallbackIters = 3.0, 600
		default:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 2048, 16
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1e-5
			epochs, fallbackIters = 2.0, 400
		}
	case totalMemGB <= 28:
		// 24 GB 档位：可适度提升 batch_size 与可训练层数。
		switch normalizedPreset {
		case PresetConservative:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 1, 1024, 12
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1e-5
			epochs, fallbackIters = 1.0, 200
		case PresetQuality:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 2, 2048, 24
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 16, 32.0, 2e-5
			epochs, fallbackIters = 3.0, 600
		default:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 2, 2048, 16
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 16, 32.0, 1e-5
			epochs, fallbackIters = 2.0, 400
		}
	default:
		// 32 GB+ 档位：支持更大的上下文与高秩配置。
		switch normalizedPreset {
		case PresetConservative:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 2, 2048, 16
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 8, 16.0, 1e-5
			epochs, fallbackIters = 1.0, 200
		case PresetQuality:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 4, 4096, 32
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 32, 64.0, 2e-5
			epochs, fallbackIters = 3.0, 600
		default:
			cfg.BatchSize, cfg.MaxSeqLength, cfg.NumLayers = 2, 2048, 24
			cfg.LoRARank, cfg.LoRAScale, cfg.LearningRate = 16, 32.0, 1e-5
			epochs, fallbackIters = 2.0, 400
		}
	}

	if trainCount > 0 {
		rawIters := int(math.Ceil(float64(trainCount) * epochs / float64(cfg.BatchSize)))
		cfg.Iters = clampInt(roundUpTo10(rawIters), 50, 5000)
	} else {
		cfg.Iters = fallbackIters
	}

	if cfg.Iters < 20 {
		cfg.StepsPerReport = maxInt(1, cfg.Iters/5)
	} else {
		cfg.StepsPerReport = 10
	}
	evalStep := clampInt(roundUpTo10(cfg.Iters/4), 10, 200)
	if evalStep > cfg.Iters {
		evalStep = cfg.Iters
	}
	cfg.StepsPerEval = evalStep
	cfg.SaveEvery = evalStep
	return cfg
}

// EstimateMemory 基于模型权重大小、量化位宽、训练超参数及系统总统一内存估算峰值内存区间与风险等级。
// UsageRatio >= 0.75 为 "warn"，>= 0.90 为 "danger"，其余为 "ok"。
func EstimateMemory(cfg RunConfig, modelSizeBytes int64, quantBits int, totalMemGB float64) MemoryEstimate {
	weightGB := 0.0
	if modelSizeBytes > 0 {
		weightGB = float64(modelSizeBytes) / gibBytes
	}

	// MLX 运行时与 Metal 命令缓冲区基础开销。
	runtimeOverheadGB := 1.6
	dequantBufferGB := 0.0
	if quantBits > 0 && quantBits <= 8 {
		dequantBufferGB = weightGB * 0.08
	}

	effectiveLayers := cfg.NumLayers
	if effectiveLayers <= 0 {
		// mlx_lm.lora 中 num_layers <= 0（如 -1）表示训练全部层，按常见 32 层估算。
		effectiveLayers = 32
	}
	layers := float64(effectiveLayers)
	rank := float64(maxInt(1, cfg.LoRARank))
	bs := float64(maxInt(1, cfg.BatchSize))
	seqK := float64(maxInt(128, cfg.MaxSeqLength)) / 1024.0

	adapterGB := 0.002 * layers * rank
	if strings.EqualFold(strings.TrimSpace(cfg.Mode), ModeDoRA) {
		adapterGB *= 1.35
	}

	// 根据权重体积与量化位宽反推参数规模系数（以 7B 为 1.0 基准）。
	approxParamsFactor := 1.0
	if weightGB > 0 {
		if quantBits > 0 && quantBits <= 8 {
			approxParamsFactor = weightGB / 4.0
		} else {
			approxParamsFactor = weightGB / 14.0
		}
		if approxParamsFactor < 0.5 {
			approxParamsFactor = 0.5
		} else if approxParamsFactor > 4.0 {
			approxParamsFactor = 4.0
		}
	}

	layerScale := layers / 16.0
	var actGB float64
	if cfg.GradCheckpoint {
		actGB = 1.3*bs*seqK*layerScale*approxParamsFactor + 0.15*bs*seqK*seqK*layerScale
	} else {
		actGB = 4.8*bs*seqK*layerScale*approxParamsFactor + 0.375*bs*seqK*seqK*layerScale
	}

	midGB := weightGB + runtimeOverheadGB + dequantBufferGB + adapterGB + actGB
	minGB := round1(midGB * 0.88)
	maxGB := round1(midGB * 1.15)
	if maxGB < minGB {
		maxGB = minGB
	}

	ratio := 0.0
	level := MemLevelOK
	advice := "预计统一内存占用处于安全范围，可直接开始训练。"
	if totalMemGB > 0 {
		ratio = round2(maxGB / totalMemGB)
		switch {
		case ratio >= 0.90:
			level = MemLevelDanger
			advice = "预计峰值内存接近或超过可用统一内存，极易触发 Metal OOM。建议立即降低 batch_size 或 max_seq_length，减少 num_layers，并确保开启 grad_checkpoint。"
		case ratio >= 0.75:
			level = MemLevelWarn
			advice = "预计峰值内存偏高（>= 75%），训练前建议关闭浏览器/虚拟机等高内存应用，或适当减小 max_seq_length / batch_size / num_layers 以留出安全余量。"
		}
	}

	return MemoryEstimate{
		MinGB:      minGB,
		MaxGB:      maxGB,
		UsageRatio: ratio,
		Level:      level,
		Advice:     advice,
	}
}

// EstimateMemoryForBackend 按运行时后端与目标 Provider 估算峰值显存/内存区间与风险等级。
// backend 为 "torch" 时使用 VRAM（CPU 为内存）作为分母，并对 DirectML/FP32 应用更高的保守系数；
// 其余后端（如 macOS "mlx"）直接复用现有 EstimateMemory 公式。
func EstimateMemoryForBackend(cfg RunConfig, modelSizeBytes int64, backend, provider string, budgetGB float64) MemoryEstimate {
	if !strings.EqualFold(strings.TrimSpace(backend), "torch") {
		quantBits := 0
		if strings.EqualFold(strings.TrimSpace(cfg.Mode), ModeQLoRA) {
			quantBits = 4
		}
		return EstimateMemory(cfg, modelSizeBytes, quantBits, budgetGB)
	}

	prov := strings.ToLower(strings.TrimSpace(provider))
	if prov == "" {
		prov = strings.ToLower(strings.TrimSpace(cfg.Provider))
	}
	if prov == "" {
		prov = "cpu"
	}
	mode := strings.ToLower(strings.TrimSpace(cfg.Mode))
	dtype := normalizeTorchDType(cfg.DType)

	weightGB := 0.0
	if modelSizeBytes > 0 {
		weightGB = float64(modelSizeBytes) / gibBytes
	}

	effectiveWeightGB := weightGB
	dequantBufferGB := 0.0
	runtimeOverheadGB := 1.4
	actFactor := 1.0
	isCPU := prov == "cpu"

	switch prov {
	case "directml":
		runtimeOverheadGB = 2.2
		if dtype == "fp32" {
			effectiveWeightGB = weightGB * 2.0
			actFactor = 2.0
		} else {
			// DirectML 在算子不兼容时会回退 FP32，因此保留保守开销系数。
			effectiveWeightGB = weightGB * 1.15
			actFactor = 1.6
		}
	case "cpu":
		runtimeOverheadGB = 1.5
		effectiveWeightGB = weightGB * 2.0
		actFactor = 1.6
	case "rocm", "xpu":
		runtimeOverheadGB = 1.6
		if mode == ModeQLoRA {
			effectiveWeightGB = weightGB * 0.32
			dequantBufferGB = weightGB * 0.08
		} else if dtype == "fp32" {
			effectiveWeightGB = weightGB * 2.0
			actFactor = 1.8
		}
	default: // cuda
		runtimeOverheadGB = 1.4
		if mode == ModeQLoRA {
			effectiveWeightGB = weightGB * 0.32
			dequantBufferGB = weightGB * 0.08
		} else if dtype == "fp32" {
			effectiveWeightGB = weightGB * 2.0
			actFactor = 1.8
		}
	}

	effectiveLayers := cfg.NumLayers
	if effectiveLayers <= 0 {
		effectiveLayers = 32
	}
	layers := float64(effectiveLayers)
	rank := float64(maxInt(1, cfg.LoRARank))
	bs := float64(maxInt(1, cfg.BatchSize))
	seqK := float64(maxInt(128, cfg.MaxSeqLength)) / 1024.0

	adapterGB := 0.004 * layers * rank
	if mode == ModeDoRA {
		adapterGB *= 1.35
	}

	approxParamsFactor := 1.0
	if weightGB > 0 {
		approxParamsFactor = weightGB / 14.0
		if approxParamsFactor < 0.3 {
			approxParamsFactor = 0.3
		} else if approxParamsFactor > 4.0 {
			approxParamsFactor = 4.0
		}
	}

	layerScale := layers / 16.0
	gradCheckpoint := cfg.GradCheckpoint || prov == "directml"
	var actGB float64
	if gradCheckpoint {
		actGB = (1.3*bs*seqK*layerScale*approxParamsFactor + 0.15*bs*seqK*seqK*layerScale) * actFactor
	} else {
		actGB = (4.8*bs*seqK*layerScale*approxParamsFactor + 0.375*bs*seqK*seqK*layerScale) * actFactor
	}

	midGB := effectiveWeightGB + runtimeOverheadGB + dequantBufferGB + adapterGB + actGB
	minGB := round1(midGB * 0.88)
	maxGB := round1(midGB * 1.15)
	if maxGB < minGB {
		maxGB = minGB
	}

	memLabel := "显存（VRAM）"
	if isCPU {
		memLabel = "系统内存"
	}

	ratio := 0.0
	level := MemLevelOK
	advice := fmt.Sprintf("预计%s占用处于安全范围，可直接开始训练。", memLabel)
	if budgetGB > 0 {
		ratio = round2(maxGB / budgetGB)
		switch {
		case ratio >= 0.90:
			level = MemLevelDanger
			if prov == "directml" || prov == "cpu" {
				advice = fmt.Sprintf("预计峰值%s接近或超过可用预算（>= 90%%），存在 OOM 风险。建议改用更小模型（如 0.5B/1.5B）、降低 batch_size 或 max_seq_length，并减少 num_layers。", memLabel)
			} else {
				advice = fmt.Sprintf("预计峰值%s接近或超过可用预算（>= 90%%），存在 OOM 风险。建议开启 QLoRA、降低 batch_size 或 max_seq_length、减少 num_layers 并开启 grad_checkpoint。", memLabel)
			}
		case ratio >= 0.75:
			level = MemLevelWarn
			advice = fmt.Sprintf("预计峰值%s偏高（>= 75%%），训练前建议关闭其他占用%s的程序，或适当减小 max_seq_length / batch_size / num_layers。", memLabel, memLabel)
		}
	}

	return MemoryEstimate{
		MinGB:      minGB,
		MaxGB:      maxGB,
		UsageRatio: ratio,
		Level:      level,
		Advice:     advice,
	}
}

type torchTrainConfigJSON struct {
	ModelPath            string  `json:"model_path"`
	DataDir              string  `json:"data_dir"`
	AdapterDir           string  `json:"adapter_dir"`
	Provider             string  `json:"provider"`
	GPUIndex             int     `json:"gpu_index"`
	Mode                 string  `json:"mode"`
	DType                string  `json:"dtype"`
	Iters                int     `json:"iters"`
	BatchSize            int     `json:"batch_size"`
	LearningRate         float64 `json:"learning_rate"`
	MaxSeqLength         int     `json:"max_seq_length"`
	NumLayers            int     `json:"num_layers"`
	LoRARank             int     `json:"lora_rank"`
	LoRAScale            float64 `json:"lora_scale"`
	LoRADropout          float64 `json:"lora_dropout"`
	GradCheckpoint       bool    `json:"grad_checkpoint"`
	MaskPrompt           bool    `json:"mask_prompt"`
	StepsPerReport       int     `json:"steps_per_report"`
	StepsPerEval         int     `json:"steps_per_eval"`
	SaveEvery            int     `json:"save_every"`
	ValBatches           int     `json:"val_batches"`
	Seed                 int     `json:"seed"`
	ResumeFromCheckpoint string  `json:"resume_from_checkpoint,omitempty"`
}

// BuildTorchConfigJSON 生成供 python/torch_train_helper.py --config 读取的 JSON 配置内容。
func BuildTorchConfigJSON(cfg RunConfig, modelPath, dataDir, adapterDir, resumeDir, provider string, gpuIndex int) ([]byte, error) {
	trimmedModel := strings.TrimSpace(modelPath)
	trimmedData := strings.TrimSpace(dataDir)
	trimmedAdapter := strings.TrimSpace(adapterDir)
	if trimmedModel == "" {
		return nil, fmt.Errorf("模型路径不能为空")
	}
	if trimmedData == "" {
		return nil, fmt.Errorf("数据集目录路径不能为空")
	}
	if trimmedAdapter == "" {
		return nil, fmt.Errorf("Adapter 输出目录不能为空")
	}

	mode, err := normalizeMode(cfg.Mode)
	if err != nil {
		return nil, err
	}
	if err := validateHyperparams(cfg); err != nil {
		return nil, err
	}

	prov := strings.ToLower(strings.TrimSpace(provider))
	if prov == "" {
		prov = strings.ToLower(strings.TrimSpace(cfg.Provider))
	}
	if prov == "" {
		prov = "cpu"
	}
	switch prov {
	case "cuda", "xpu", "rocm", "directml", "cpu":
	default:
		return nil, errorsx.New("invalid_config", fmt.Sprintf("不支持的计算后端 %q（可选 cuda / xpu / rocm / directml / cpu）。", prov), "provider="+prov)
	}

	dtype := strings.ToLower(strings.TrimSpace(cfg.DType))
	if dtype == "" {
		dtype = "auto"
	}
	switch dtype {
	case "auto", "fp32", "float32", "fp16", "float16", "bf16", "bfloat16":
		dtype = normalizeTorchDType(dtype)
	default:
		return nil, errorsx.New("invalid_config", fmt.Sprintf("不支持的训练精度 %q（可选 auto / fp32 / fp16 / bf16）。", cfg.DType), "dtype="+dtype)
	}

	if gpuIndex < 0 {
		gpuIndex = 0
	}

	doc := torchTrainConfigJSON{
		ModelPath:            trimmedModel,
		DataDir:              trimmedData,
		AdapterDir:           trimmedAdapter,
		Provider:             prov,
		GPUIndex:             gpuIndex,
		Mode:                 mode,
		DType:                dtype,
		Iters:                cfg.Iters,
		BatchSize:            cfg.BatchSize,
		LearningRate:         cfg.LearningRate,
		MaxSeqLength:         cfg.MaxSeqLength,
		NumLayers:            cfg.NumLayers,
		LoRARank:             cfg.LoRARank,
		LoRAScale:            cfg.LoRAScale,
		LoRADropout:          cfg.LoRADropout,
		GradCheckpoint:       cfg.GradCheckpoint || prov == "directml",
		MaskPrompt:           cfg.MaskPrompt,
		StepsPerReport:       cfg.StepsPerReport,
		StepsPerEval:         cfg.StepsPerEval,
		SaveEvery:            cfg.SaveEvery,
		ValBatches:           cfg.ValBatches,
		Seed:                 cfg.Seed,
		ResumeFromCheckpoint: strings.TrimSpace(resumeDir),
	}

	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("序列化 PyTorch 训练配置 JSON 失败: %w", err)
	}
	return out, nil
}

func normalizeTorchDType(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "fp32", "float32":
		return "fp32"
	case "fp16", "float16":
		return "fp16"
	case "bf16", "bfloat16":
		return "bf16"
	default:
		return "auto"
	}
}

// BuildYAML 生成严格对齐 `mlx_lm.lora -c` 的 YAML 配置文件内容。
// 其中 "qlora" 模式会映射为 fine_tune_type: "lora"（配合量化底座模型运行）；
// 当 cfg.ParentCheckpoint 非空时会写入 resume_adapter_file 字段。
func BuildYAML(modelPath, dataDir, adapterDir string, cfg RunConfig) ([]byte, error) {
	trimmedModel := strings.TrimSpace(modelPath)
	trimmedData := strings.TrimSpace(dataDir)
	trimmedAdapter := strings.TrimSpace(adapterDir)
	if trimmedModel == "" {
		return nil, fmt.Errorf("模型路径不能为空")
	}
	if trimmedData == "" {
		return nil, fmt.Errorf("数据集目录路径不能为空")
	}
	if trimmedAdapter == "" {
		return nil, fmt.Errorf("Adapter 输出目录不能为空")
	}

	fineTuneType, err := resolveFineTuneType(cfg.Mode)
	if err != nil {
		return nil, err
	}
	if err := validateHyperparams(cfg); err != nil {
		return nil, err
	}

	doc := mlxLoraConfigYAML{
		Model:        trimmedModel,
		Data:         trimmedData,
		Train:        true,
		FineTuneType: fineTuneType,
		Iters:        cfg.Iters,
		BatchSize:    cfg.BatchSize,
		LearningRate: yamlFloat(cfg.LearningRate),
		MaxSeqLength: cfg.MaxSeqLength,
		NumLayers:    cfg.NumLayers,
		LoRAParameters: loraParametersYAML{
			Rank:    cfg.LoRARank,
			Scale:   yamlFloat(cfg.LoRAScale),
			Dropout: yamlFloat(cfg.LoRADropout),
		},
		GradCheckpoint:    cfg.GradCheckpoint,
		MaskPrompt:        cfg.MaskPrompt,
		StepsPerReport:    cfg.StepsPerReport,
		StepsPerEval:      cfg.StepsPerEval,
		SaveEvery:         cfg.SaveEvery,
		ValBatches:        cfg.ValBatches,
		Seed:              cfg.Seed,
		AdapterPath:       trimmedAdapter,
		ResumeAdapterFile: strings.TrimSpace(cfg.ParentCheckpoint),
	}

	out, err := yaml.Marshal(doc)
	if err != nil {
		return nil, fmt.Errorf("序列化训练配置 YAML 失败: %w", err)
	}
	return out, nil
}

func validateHyperparams(cfg RunConfig) error {
	invalid := func(field, msg string) error {
		return errorsx.New("invalid_config", msg, fmt.Sprintf("invalid %s", field))
	}
	if cfg.Iters <= 0 {
		return invalid("iters", "训练步数 iters 必须大于 0。")
	}
	if cfg.BatchSize <= 0 {
		return invalid("batch_size", "batch_size 必须大于 0。")
	}
	if cfg.MaxSeqLength <= 0 {
		return invalid("max_seq_length", "max_seq_length 必须大于 0。")
	}
	if math.IsNaN(cfg.LearningRate) || math.IsInf(cfg.LearningRate, 0) || cfg.LearningRate <= 0 {
		return invalid("learning_rate", "learning_rate 必须为大于 0 的有限数值。")
	}
	if cfg.NumLayers == 0 || cfg.NumLayers < -1 {
		return invalid("num_layers", "num_layers 必须为 -1（全部层）或大于 0 的整数。")
	}
	if cfg.LoRARank <= 0 {
		return invalid("lora_rank", "lora_rank 必须大于 0。")
	}
	if math.IsNaN(cfg.LoRAScale) || math.IsInf(cfg.LoRAScale, 0) || cfg.LoRAScale <= 0 {
		return invalid("lora_scale", "lora_scale 必须为大于 0 的有限数值。")
	}
	if math.IsNaN(cfg.LoRADropout) || math.IsInf(cfg.LoRADropout, 0) || cfg.LoRADropout < 0 || cfg.LoRADropout >= 1 {
		return invalid("lora_dropout", "lora_dropout 必须在 [0, 1) 范围内。")
	}
	if cfg.StepsPerReport <= 0 {
		return invalid("steps_per_report", "steps_per_report 必须大于 0（否则会触发除以零错误）。")
	}
	if cfg.StepsPerEval <= 0 {
		return invalid("steps_per_eval", "steps_per_eval 必须大于 0（否则会触发除以零错误）。")
	}
	if cfg.SaveEvery <= 0 {
		return invalid("save_every", "save_every 必须大于 0（否则会触发除以零错误）。")
	}
	if cfg.ValBatches == 0 || cfg.ValBatches < -1 {
		return invalid("val_batches", "val_batches 必须为 -1（全部验证集）或大于 0 的整数。")
	}
	return nil
}

func normalizeMode(mode string) (string, error) {
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "" {
		return ModeLoRA, nil
	}
	switch m {
	case ModeLoRA, ModeDoRA, ModeQLoRA:
		return m, nil
	default:
		return "", fmt.Errorf("不支持的微调模式 %q（仅支持 lora / dora / qlora）", mode)
	}
}

func resolveFineTuneType(mode string) (string, error) {
	normalized, err := normalizeMode(mode)
	if err != nil {
		return "", err
	}
	if normalized == ModeQLoRA {
		return ModeLoRA, nil
	}
	return normalized, nil
}

func roundUpTo10(n int) int {
	if n <= 0 {
		return 0
	}
	return ((n + 9) / 10) * 10
}

func clampInt(v, minVal, maxVal int) int {
	if v < minVal {
		return minVal
	}
	if v > maxVal {
		return maxVal
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func round1(v float64) float64 {
	return math.Round(v*10) / 10
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
