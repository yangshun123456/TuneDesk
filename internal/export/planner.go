package export

import (
	"fmt"
	"math"
	"strings"

	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/model"
)

// TargetFormat 表示 GGUF 导出目标量化格式。
type TargetFormat string

const (
	// TargetF16 表示未量化的 FP16 GGUF。
	TargetF16 TargetFormat = "f16"
	// TargetQ80 表示 Q8_0 量化 GGUF。
	TargetQ80 TargetFormat = "q8_0"
	// TargetQ5KM 表示 Q5_K_M 量化 GGUF。
	TargetQ5KM TargetFormat = "q5_k_m"
	// TargetQ4KM 表示 Q4_K_M 量化 GGUF。
	TargetQ4KM TargetFormat = "q4_k_m"
	// TargetQ40 表示 Q4_0 量化 GGUF。
	TargetQ40 TargetFormat = "q4_0"

	// RouteNativeF16 表示使用 mlx_lm.fuse --export-gguf 原生快速导出 F16。
	RouteNativeF16 = "native_f16"
	// RouteLlamaCPP 表示使用 llama.cpp（convert_hf_to_gguf.py + 可选 llama-quantize）通用导出路径。
	RouteLlamaCPP = "llama_cpp"

	// CodeInsufficientDisk 表示磁盘预检剩余空间不足错误码。
	CodeInsufficientDisk = "insufficient_disk"

	gibBytes = int64(1024 * 1024 * 1024)
)

// Plan 描述 GGUF 导出的路由决策、依赖要求、临时/最终/峰值磁盘空间估算及风险提示。
type Plan struct {
	Route           string   `json:"route"`
	NeedsDequantize bool     `json:"needs_dequantize"`
	NeedsLlamaCPP   bool     `json:"needs_llama_cpp"`
	NeedsGGUFVenv   bool     `json:"needs_gguf_venv"`
	EstTempBytes    int64    `json:"est_temp_bytes"`
	EstFinalBytes   int64    `json:"est_final_bytes"`
	PeakDiskBytes   int64    `json:"peak_disk_bytes"`
	Warnings        []string `json:"warnings"`
}

// NormalizeTargetFormat 规范化目标格式为小写去空白形式。
func NormalizeTargetFormat(target TargetFormat) TargetFormat {
	return TargetFormat(strings.ToLower(strings.TrimSpace(string(target))))
}

// IsValidTargetFormat 校验目标格式是否在支持清单内。
func IsValidTargetFormat(target TargetFormat) bool {
	switch NormalizeTargetFormat(target) {
	case TargetF16, TargetQ80, TargetQ5KM, TargetQ4KM, TargetQ40:
		return true
	default:
		return false
	}
}

// QuantizeLevel 返回传递给 llama-quantize 的大写量化等级名称；f16 返回空串。
func (t TargetFormat) QuantizeLevel() string {
	switch NormalizeTargetFormat(t) {
	case TargetQ80:
		return "Q8_0"
	case TargetQ5KM:
		return "Q5_K_M"
	case TargetQ4KM:
		return "Q4_K_M"
	case TargetQ40:
		return "Q4_0"
	default:
		return ""
	}
}

// BuildPlan 使用默认 MLX 后端根据模型架构、量化位数、磁盘体积、目标格式及依赖就绪状态生成 GGUF 导出计划。
func BuildPlan(modelType string, quantBits int, modelSizeBytes int64, target TargetFormat, llamaReady, ggufVenvReady bool) Plan {
	return BuildPlanForBackend("mlx", modelType, quantBits, modelSizeBytes, target, llamaReady, ggufVenvReady)
}

// BuildPlanForBackend 根据运行后端（"mlx"|"torch"）、模型架构、量化位数、磁盘体积、目标格式及依赖就绪状态生成 GGUF 导出计划。
// 在 "torch"（Windows）后端下始终选择 RouteLlamaCPP，绝不使用 mlx_lm 原生 RouteNativeF16。
func BuildPlanForBackend(backend, modelType string, quantBits int, modelSizeBytes int64, target TargetFormat, llamaReady, ggufVenvReady bool) Plan {
	isTorch := strings.EqualFold(strings.TrimSpace(backend), "torch")
	normalizedTarget := NormalizeTargetFormat(target)
	if normalizedTarget == "" {
		normalizedTarget = TargetF16
	}
	if modelSizeBytes < 0 {
		modelSizeBytes = 0
	}

	isNativeArch := !isTorch && model.IsNativeGGUFModelType(modelType)
	route := RouteLlamaCPP
	if isNativeArch && normalizedTarget == TargetF16 {
		route = RouteNativeF16
	}

	needsDequant := quantBits > 0
	needsLlama := route == RouteLlamaCPP
	needsGGUF := route == RouteLlamaCPP

	// 量化底座需先反量化至 FP16，按位数比值估算膨胀后的 FP16 体积。
	estFP16Bytes := modelSizeBytes
	if quantBits > 0 && quantBits < 16 {
		estFP16Bytes = int64(float64(modelSizeBytes) * (16.0 / float64(quantBits)))
	}

	estFinalBytes := estimateFinalBytes(estFP16Bytes, normalizedTarget)
	var estTempBytes int64
	switch route {
	case RouteNativeF16:
		// mlx_lm.fuse --export-gguf 会同时生成临时 FP16 HF 权重与 F16 GGUF 文件。
		estTempBytes = estFP16Bytes
	default:
		if normalizedTarget == TargetF16 {
			// 通用 F16 路径峰值：临时 FP16 HF 目录 + 目标 F16 GGUF。
			estTempBytes = estFP16Bytes
		} else {
			// 通用量化路径峰值：临时 FP16 HF 目录 + 临时 F16 GGUF + 最终量化 GGUF。
			estTempBytes = estFP16Bytes * 2
		}
	}

	peakBytes := estTempBytes + estFinalBytes
	warnings := make([]string, 0)

	if route == RouteLlamaCPP {
		if isTorch {
			warnings = append(warnings, "当前后端（PyTorch/Windows）统一使用 llama.cpp 通用路径导出 GGUF。")
		} else if !isNativeArch {
			warnings = append(warnings, fmt.Sprintf("模型架构 %q 不支持 mlx_lm 原生 --export-gguf，已自动切换至 llama.cpp 通用转换路径。", strings.TrimSpace(modelType)))
		} else if normalizedTarget != TargetF16 {
			warnings = append(warnings, fmt.Sprintf("目标格式 %s 需经由 llama.cpp（llama-quantize）量化生成，已自动切换至通用转换路径。", strings.ToUpper(string(normalizedTarget))))
		}
	}

	if needsDequant {
		warnings = append(warnings, fmt.Sprintf("当前底座为 %d-bit 量化模型，导出前需先反量化为 FP16 中间权重，临时磁盘占用将显著高于原模型体积（预计 FP16 约 %s GB）。", quantBits, formatGB(estFP16Bytes)))
	}

	if needsLlama && !llamaReady {
		if isTorch {
			warnings = append(warnings, "未检测到完整的 llama.cpp 转换工具：缺少 convert_hf_to_gguf.py 时可前往「环境设置」点击「补齐 GGUF 依赖」自动下载；缺少 llama-quantize.exe 时请下载官方 llama.cpp Windows 发行包并在「环境设置」中配置 custom_llama_cpp_dir（本地 llama.cpp 目录）。")
		} else {
			warnings = append(warnings, "未检测到完整的 llama.cpp 转换工具（convert_hf_to_gguf.py / llama-quantize），请先执行 brew install llama.cpp 或在设置中指定本地目录。")
		}
	}
	if needsGGUF && !ggufVenvReady {
		if isTorch {
			warnings = append(warnings, "torch-venv 尚未补齐 GGUF 转换依赖，请先前往「环境设置」点击「补齐 GGUF 依赖」。")
		} else {
			warnings = append(warnings, "独立 GGUF 转换环境（gguf-venv）尚未就绪，请先前往「环境设置」安装 GGUF 转换依赖。")
		}
	}

	return Plan{
		Route:           route,
		NeedsDequantize: needsDequant,
		NeedsLlamaCPP:   needsLlama,
		NeedsGGUFVenv:   needsGGUF,
		EstTempBytes:    estTempBytes,
		EstFinalBytes:   estFinalBytes,
		PeakDiskBytes:   peakBytes,
		Warnings:        warnings,
	}
}

func estimateFinalBytes(estFP16Bytes int64, target TargetFormat) int64 {
	if estFP16Bytes <= 0 {
		return 0
	}
	var ratio float64
	switch target {
	case TargetF16:
		ratio = 1.0
	case TargetQ80:
		ratio = 0.55
	case TargetQ5KM:
		ratio = 0.36
	case TargetQ4KM:
		ratio = 0.30
	case TargetQ40:
		ratio = 0.28
	default:
		ratio = 1.0
	}
	out := int64(float64(estFP16Bytes) * ratio)
	if out <= 0 {
		return 1
	}
	return out
}

// CheckDiskSpace 校验剩余磁盘空间是否满足峰值估算并额外预留 10% 安全缓冲。
func CheckDiskSpace(freeBytes, peakBytes int64) error {
	if peakBytes <= 0 {
		return nil
	}
	if freeBytes < 0 {
		freeBytes = 0
	}
	buffer := peakBytes / 10
	required := int64(math.MaxInt64)
	if peakBytes <= math.MaxInt64-buffer {
		required = peakBytes + buffer
	}
	if freeBytes >= required {
		return nil
	}

	needStr := formatGB(required)
	freeStr := formatGB(freeBytes)
	msg := fmt.Sprintf(
		"磁盘空间不足：预计需要 %s GB / 当前剩余 %s GB（已含 10%% 安全缓冲），请清理磁盘空间或在设置中更换产物目录后重试。",
		needStr,
		freeStr,
	)
	raw := fmt.Sprintf("free_bytes=%d required_bytes=%d peak_bytes=%d", freeBytes, required, peakBytes)
	return errorsx.New(CodeInsufficientDisk, msg, raw)
}

func formatGB(bytes int64) string {
	if bytes <= 0 {
		return "0.0"
	}
	gb := float64(bytes) / float64(gibBytes)
	if gb < 1.0 {
		return fmt.Sprintf("%.2f", gb)
	}
	return fmt.Sprintf("%.1f", gb)
}

// BuildModelfile 根据 GGUF 文件路径、模型家族与可选系统提示词生成 Ollama Modelfile 内容。
func BuildModelfile(ggufPath, modelType, systemPrompt string) string {
	var b strings.Builder
	trimmedPath := strings.TrimSpace(ggufPath)
	fmt.Fprintf(&b, "FROM %q\n\n", trimmedPath)

	mt := strings.ToLower(strings.TrimSpace(modelType))
	switch {
	case strings.Contains(mt, "qwen"):
		b.WriteString("# Qwen / ChatML 对话模板与默认参数\n")
		b.WriteString("TEMPLATE \"\"\"{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}\n{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n\"\"\"\n")
		b.WriteString("PARAMETER stop \"<|im_end|>\"\n")
		b.WriteString("PARAMETER stop \"<|endoftext|>\"\n")
		b.WriteString("PARAMETER temperature 0.7\n")
		b.WriteString("PARAMETER top_p 0.9\n")
	case strings.Contains(mt, "llama"):
		b.WriteString("# Llama 3 对话模板与默认参数\n")
		b.WriteString("TEMPLATE \"\"\"{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{ end }}\n{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n\"\"\"\n")
		b.WriteString("PARAMETER stop \"<|eot_id|>\"\n")
		b.WriteString("PARAMETER stop \"<|end_of_text|>\"\n")
		b.WriteString("PARAMETER temperature 0.7\n")
		b.WriteString("PARAMETER top_p 0.9\n")
	case strings.Contains(mt, "gemma"):
		b.WriteString("# Gemma 对话模板与默认参数\n")
		b.WriteString("TEMPLATE \"\"\"{{- $sys := .System }}{{- range .Messages }}{{- if eq .Role \"user\" }}<start_of_turn>user\n{{ if $sys }}{{ $sys }}\n\n{{ $sys = \"\" }}{{ end }}{{ .Content }}<end_of_turn>\n{{ else if eq .Role \"assistant\" }}<start_of_turn>model\n{{ .Content }}<end_of_turn>\n{{ end }}{{- end }}<start_of_turn>model\n\"\"\"\n")
		b.WriteString("PARAMETER stop \"<end_of_turn>\"\n")
		b.WriteString("PARAMETER temperature 0.7\n")
		b.WriteString("PARAMETER top_p 0.9\n")
	case strings.Contains(mt, "deepseek"):
		b.WriteString("# DeepSeek 对话模板与默认参数\n")
		b.WriteString("TEMPLATE \"\"\"{{- if .System }}{{ .System }}\n\n{{ end }}\n{{- range .Messages }}{{ if eq .Role \"user\" }}<｜User｜>{{ .Content }}{{ else if eq .Role \"assistant\" }}<｜Assistant｜>{{ .Content }}<｜end▁of▁sentence｜>{{ end }}{{ end }}<｜Assistant｜>\"\"\"\n")
		b.WriteString("PARAMETER stop \"<｜end▁of▁sentence｜>\"\n")
		b.WriteString("PARAMETER temperature 0.6\n")
		b.WriteString("PARAMETER top_p 0.95\n")
	case strings.Contains(mt, "mistral") || strings.Contains(mt, "mixtral"):
		b.WriteString("# Mistral / Mixtral 对话模板与默认参数\n")
		b.WriteString("TEMPLATE \"\"\"{{- $sys := .System }}{{- range .Messages }}{{- if eq .Role \"user\" }}[INST] {{ if $sys }}{{ $sys }}\n\n{{ $sys = \"\" }}{{ end }}{{ .Content }} [/INST]{{ else if eq .Role \"assistant\" }} {{ .Content }}</s>{{ end }}{{- end }}\"\"\"\n")
		b.WriteString("PARAMETER temperature 0.7\n")
		b.WriteString("PARAMETER top_p 0.9\n")
	default:
		b.WriteString("# 通用对话模型默认参数（如架构使用自定义模板，请按需补充 TEMPLATE）\n")
		b.WriteString("PARAMETER temperature 0.7\n")
		b.WriteString("PARAMETER top_p 0.9\n")
	}

	if sys := strings.TrimSpace(systemPrompt); sys != "" {
		safeSys := strings.ReplaceAll(sys, `"""`, `\"\"\"`)
		b.WriteString("\nSYSTEM \"\"\"\n")
		b.WriteString(safeSys)
		b.WriteString("\n\"\"\"\n")
	}

	return b.String()
}
