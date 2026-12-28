package model

import "strings"

// PresetModel 描述内置推荐的 mlx-community 模型条目。
type PresetModel struct {
	RepoID      string   `json:"repo_id"`
	Title       string   `json:"title"`
	Family      string   `json:"family"`
	Params      string   `json:"params"`
	QuantBits   int      `json:"quant_bits"`
	MinMemGB    int      `json:"min_mem_gb"`
	Description string   `json:"description"`
	Tags        []string `json:"tags"`
	Capability  string   `json:"capability,omitempty"`
}

var defaultPresets = []PresetModel{
	{
		RepoID:      "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		Title:       "Qwen2.5 0.5B 指令微调（4-bit）",
		Family:      "qwen2",
		Params:      "0.5B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "极速轻量中文模型，适合新手跑通微调流程、验证数据格式与快速实验。",
		Tags:        []string{"推荐入门", "中文友好", "8GB可跑"},
	},
	{
		RepoID:      "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
		Title:       "Qwen2.5 1.5B 指令微调（4-bit）",
		Family:      "qwen2",
		Params:      "1.5B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "兼顾速度与中文理解能力，8GB 统一内存即可流畅进行 LoRA / QLoRA 微调。",
		Tags:        []string{"中文主力", "轻量微调", "8GB可跑"},
	},
	{
		RepoID:      "mlx-community/Qwen2.5-3B-Instruct-4bit",
		Title:       "Qwen2.5 3B 指令微调（4-bit）",
		Family:      "qwen2",
		Params:      "3B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "在 8GB 内存上限附近提供更强指令遵循与对话质量，适合日常业务微调。",
		Tags:        []string{"性价比高", "中文友好", "8GB推荐"},
	},
	{
		RepoID:      "mlx-community/Qwen2.5-7B-Instruct-4bit",
		Title:       "Qwen2.5 7B 指令微调（4-bit）",
		Family:      "qwen2",
		Params:      "7B",
		QuantBits:   4,
		MinMemGB:    16,
		Description: "中文问答、总结与工具调用综合能力突出，建议 16GB 及以上内存设备使用。",
		Tags:        []string{"综合主力", "中文强", "16GB推荐"},
	},
	{
		RepoID:      "mlx-community/Llama-3.2-1B-Instruct-4bit",
		Title:       "Llama 3.2 1B 指令微调（4-bit）",
		Family:      "llama",
		Params:      "1B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "轻量 Llama 架构，支持 MLX 原生快速导出 GGUF（F16）至 Ollama。",
		Tags:        []string{"轻量", "原生GGUF", "8GB可跑"},
	},
	{
		RepoID:      "mlx-community/Llama-3.2-3B-Instruct-4bit",
		Title:       "Llama 3.2 3B 指令微调（4-bit）",
		Family:      "llama",
		Params:      "3B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "多语言均衡的 3B 模型，兼容原生 GGUF 导出路径，适合端侧部署测试。",
		Tags:        []string{"端侧部署", "原生GGUF", "8GB推荐"},
	},
	{
		RepoID:      "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
		Title:       "Llama 3.1 8B 指令微调（4-bit）",
		Family:      "llama",
		Params:      "8B",
		QuantBits:   4,
		MinMemGB:    16,
		Description: "经典 8B 开源底座，生态完善且支持原生 GGUF 快速导出，适合英文与代码任务。",
		Tags:        []string{"经典底座", "原生GGUF", "16GB推荐"},
	},
	{
		RepoID:      "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
		Title:       "Mistral 7B v0.3 指令微调（4-bit）",
		Family:      "mistral",
		Params:      "7B",
		QuantBits:   4,
		MinMemGB:    16,
		Description: "长文本与英文指令表现稳定，兼容原生 GGUF 导出与主流本地推理框架。",
		Tags:        []string{"英文优秀", "原生GGUF", "16GB推荐"},
	},
	{
		RepoID:      "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
		Title:       "DeepSeek R1 蒸馏 Qwen 7B（4-bit）",
		Family:      "qwen2",
		Params:      "7B",
		QuantBits:   4,
		MinMemGB:    16,
		Description: "具备思维链推理能力的蒸馏模型，适合逻辑分析、数学推理与实验对话。",
		Tags:        []string{"推理增强", "中文友好", "16GB推荐"},
	},
	{
		RepoID:      "mlx-community/gemma-2-2b-it-4bit",
		Title:       "Gemma 2 2B 指令微调（4-bit）",
		Family:      "gemma2",
		Params:      "2B",
		QuantBits:   4,
		MinMemGB:    8,
		Description: "Google 轻量高效架构，生成速度较快，适合 8GB/16GB 设备做轻量对话实验。",
		Tags:        []string{"轻量高速", "8GB可跑"},
	},
	{
		RepoID:      "mlx-community/Qwen3-ASR-0.6B-8bit",
		Title:       "Qwen3-ASR 0.6B 语音识别（MLX 8-bit）",
		Family:      "qwen3_asr",
		Params:      "0.6B",
		QuantBits:   8,
		MinMemGB:    4,
		Description: "Apple Silicon 原生 Metal 加速语音识别模型，支持文件转写与实时麦克风出字（搭配 mlx-audio-venv）。",
		Tags:        []string{"语音识别", "Metal加速"},
		Capability:  CapabilityASR,
	},
	{
		RepoID:      "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
		Title:       "Qwen3-TTS 0.6B 预设音色（MLX 8-bit）",
		Family:      "qwen3_tts",
		Params:      "0.6B",
		QuantBits:   8,
		MinMemGB:    4,
		Description: "免参考音频、免 espeak-ng 的本地中文/多语言语音合成模型，下载即选即用（搭配 mlx-audio-venv）。",
		Tags:        []string{"语音合成", "免参考音频"},
		Capability:  CapabilityTTS,
	},
}

var hfDefaultPresets = []PresetModel{
	{
		RepoID:      "Qwen/Qwen2.5-0.5B-Instruct",
		Title:       "Qwen2.5 0.5B 指令微调（HF 原版）",
		Family:      "qwen2",
		Params:      "0.5B",
		QuantBits:   0,
		MinMemGB:    4,
		Description: "轻量级标准 Hugging Face 中文模型，适合 CPU / DirectML 快速验证微调流程。",
		Tags:        []string{"推荐入门", "中文友好", "DirectML推荐"},
	},
	{
		RepoID:      "Qwen/Qwen2.5-1.5B-Instruct",
		Title:       "Qwen2.5 1.5B 指令微调（HF 原版）",
		Family:      "qwen2",
		Params:      "1.5B",
		QuantBits:   0,
		MinMemGB:    6,
		Description: "兼顾速度与中文效果的标准 HF 模型，适合 DirectML 或 6GB+ 显存设备微调。",
		Tags:        []string{"中文主力", "轻量微调", "DirectML可跑"},
	},
	{
		RepoID:      "Qwen/Qwen2.5-3B-Instruct",
		Title:       "Qwen2.5 3B 指令微调（HF 原版）",
		Family:      "qwen2",
		Params:      "3B",
		QuantBits:   0,
		MinMemGB:    8,
		Description: "指令遵循与对话质量均衡，CUDA 8GB 可运行 QLoRA，DirectML 建议 12GB+ 显存。",
		Tags:        []string{"性价比高", "中文友好", "CUDA推荐"},
	},
	{
		RepoID:      "Qwen/Qwen2.5-7B-Instruct",
		Title:       "Qwen2.5 7B 指令微调（HF 原版）",
		Family:      "qwen2",
		Params:      "7B",
		QuantBits:   0,
		MinMemGB:    16,
		Description: "中文问答、总结与工具调用能力突出，建议 NVIDIA CUDA QLoRA（12GB+ 显存）或 16GB+ 显存使用。",
		Tags:        []string{"综合主力", "中文强", "QLoRA推荐"},
	},
	{
		RepoID:      "meta-llama/Llama-3.2-1B-Instruct",
		Title:       "Llama 3.2 1B 指令微调（HF 原版）",
		Family:      "llama",
		Params:      "1B",
		QuantBits:   0,
		MinMemGB:    6,
		Description: "轻量 Llama 架构标准权重，兼容性好，适合端侧微调与 GGUF 导出（需 HF 授权）。",
		Tags:        []string{"轻量", "需授权", "DirectML可跑"},
	},
	{
		RepoID:      "meta-llama/Llama-3.2-3B-Instruct",
		Title:       "Llama 3.2 3B 指令微调（HF 原版）",
		Family:      "llama",
		Params:      "3B",
		QuantBits:   0,
		MinMemGB:    8,
		Description: "多语言均衡的 3B 标准 HF 模型，生态成熟，适合对话微调与部署测试（需 HF 授权）。",
		Tags:        []string{"端侧部署", "需授权", "CUDA推荐"},
	},
	{
		RepoID:      "meta-llama/Llama-3.1-8B-Instruct",
		Title:       "Llama 3.1 8B 指令微调（HF 原版）",
		Family:      "llama",
		Params:      "8B",
		QuantBits:   0,
		MinMemGB:    16,
		Description: "经典 8B 开源底座，建议搭配 CUDA 4-bit QLoRA 使用（需 HF 授权）。",
		Tags:        []string{"经典底座", "需授权", "QLoRA推荐"},
	},
	{
		RepoID:      "mistralai/Mistral-7B-Instruct-v0.3",
		Title:       "Mistral 7B v0.3 指令微调（HF 原版）",
		Family:      "mistral",
		Params:      "7B",
		QuantBits:   0,
		MinMemGB:    16,
		Description: "长文本与英文指令表现稳定，建议 CUDA QLoRA 或大显存显卡微调。",
		Tags:        []string{"英文优秀", "QLoRA推荐"},
	},
	{
		RepoID:      "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
		Title:       "DeepSeek R1 蒸馏 Qwen 7B（HF 原版）",
		Family:      "qwen2",
		Params:      "7B",
		QuantBits:   0,
		MinMemGB:    16,
		Description: "具备思维链推理能力的蒸馏模型，适合逻辑分析、数学推理与实验对话。",
		Tags:        []string{"推理增强", "中文友好", "QLoRA推荐"},
	},
	{
		RepoID:      "google/gemma-2-2b-it",
		Title:       "Gemma 2 2B 指令微调（HF 原版）",
		Family:      "gemma2",
		Params:      "2B",
		QuantBits:   0,
		MinMemGB:    8,
		Description: "Google 轻量高效架构，适合轻量对话微调实验（需 HF 授权）。",
		Tags:        []string{"轻量高速", "需授权"},
	},
	{
		RepoID:      "Qwen/Qwen3-ASR-0.6B",
		Title:       "Qwen3-ASR 0.6B 语音识别（HF 原版）",
		Family:      "qwen3_asr",
		Params:      "0.6B",
		QuantBits:   0,
		MinMemGB:    4,
		Description: "官方 Qwen3-ASR 轻量语音识别模型，兼容 Windows CUDA/CPU（搭配 qwen-audio-venv）。",
		Tags:        []string{"语音识别", "官方原版"},
		Capability:  CapabilityASR,
	},
	{
		RepoID:      "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
		Title:       "Qwen3-TTS 0.6B 预设音色（HF 原版）",
		Family:      "qwen3_tts",
		Params:      "0.6B",
		QuantBits:   0,
		MinMemGB:    4,
		Description: "官方免参考音频 CustomVoice 语音合成模型，兼容 Windows CUDA/CPU（搭配 qwen-audio-venv）。",
		Tags:        []string{"语音合成", "免参考音频"},
		Capability:  CapabilityTTS,
	},
}

// DefaultPresets 返回内置推荐模型列表的独立副本，避免调用方修改全局切片。
func DefaultPresets() []PresetModel {
	return clonePresets(defaultPresets)
}

// PresetsForBackend 按运行时后端返回对应的推荐模型列表副本。
// "torch" 返回标准 Hugging Face 模型预设，"mlx" 及其他值返回现有的 mlx-community 预设。
func PresetsForBackend(backend string) []PresetModel {
	if strings.EqualFold(strings.TrimSpace(backend), "torch") {
		return clonePresets(hfDefaultPresets)
	}
	return clonePresets(defaultPresets)
}

func clonePresets(src []PresetModel) []PresetModel {
	out := make([]PresetModel, len(src))
	for i, p := range src {
		cp := p
		if len(p.Tags) > 0 {
			cp.Tags = append([]string(nil), p.Tags...)
		}
		out[i] = cp
	}
	return out
}

// IsNativeGGUFModelType 判断 model_type 是否支持 mlx_lm 原生 --export-gguf 路径。
// 仅 llama、mistral、mixtral 返回 true，其余（如 qwen2、gemma2、phi3 等）返回 false。
func IsNativeGGUFModelType(modelType string) bool {
	switch strings.ToLower(strings.TrimSpace(modelType)) {
	case "llama", "mistral", "mixtral":
		return true
	default:
		return false
	}
}
