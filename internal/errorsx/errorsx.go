package errorsx

import (
	"fmt"
	"regexp"
	"strings"
)

const (
	CodeUnsupportedArch     = "unsupported_arch"
	CodeNetworkTimeout      = "network_timeout"
	CodeHFAuthGated         = "hf_auth_gated"
	CodeJSONLFormat         = "jsonl_format"
	CodeMetalOOM            = "metal_oom"
	CodeGGUFUnsupportedArch = "gguf_unsupported_arch"
	CodeMissingLlamaCPP     = "missing_llamacpp"
	CodeMissingDependency   = "missing_dependency"
	CodePortInUse           = "port_in_use"
	CodeUnknown             = "unknown"
)

// AppError 表示可展示给用户的双层错误信息：中文操作建议 + 可折叠原始详情。
type AppError struct {
	Code        string `json:"code"`
	UserMessage string `json:"user_message"`
	RawDetail   string `json:"raw_detail"`
}

func (e AppError) Error() string {
	if e.UserMessage != "" {
		return e.UserMessage
	}
	return e.RawDetail
}

// New 构造一个结构化 AppError。
func New(code, userMsg, raw string) AppError {
	return AppError{
		Code:        code,
		UserMessage: userMsg,
		RawDetail:   raw,
	}
}

var (
	reLineNumber   = regexp.MustCompile(`(?i)(?:line|lineno|第)\s*(\d+)`)
	reMetalOOM     = regexp.MustCompile(`(?i)(out of memory|kiorreturnoutofmemory|kiogpucommandbuffercallbackerroroutofmemory|insufficient memory|cannot allocate memory|memoryerror|working_set_size|\[metal\].*(?:memory|alloc|buffer|oom)|gpu.*out of memory|\boom\b)`)
	reGGUFArch     = regexp.MustCompile(`(?i)(export[-_]gguf|gguf).*(not support|unsupported|does not support|only supports|not implemented)|(not support|unsupported|does not support).*(export[-_]gguf|gguf)`)
	reLlamaMissing        = regexp.MustCompile(`(?i)(llama-quantize|convert_hf_to_gguf(?:\.py)?).*(not found|no such file|missing|cannot find|找不到|不存在)|(not found|no such file|missing|cannot find|找不到|不存在).*(llama-quantize|convert_hf_to_gguf(?:\.py)?)`)
	reMissingTransformers = regexp.MustCompile(`(?i)(?:no module named ['"]?transformers['"]?|未安装\s*transformers)`)
	reHFGated      = regexp.MustCompile(`(?i)(gatedrepoerror|gated repo|cannot access gated|access to model.*restricted|\b401\b.*(?:unauthorized|client error|huggingface|hf|repo|model)|\b403\b.*(?:forbidden|client error|restricted|huggingface|hf|repo|model)|unauthorized.*huggingface|forbidden.*model)`)
	reArchBad      = regexp.MustCompile(`(?i)(only supports apple silicon|not apple silicon|apple silicon required|arm64 required|incompatible architecture|intel mac|unsupported arch|非\s*apple\s*silicon|(?:detected|running on|unsupported|incompatible).*x86_64|x86_64.*(?:not support|unsupported|incompatible))`)
	reJSONLBad     = regexp.MustCompile(`(?i)(jsondecodeerror|unicodedecodeerror|invalid json|expecting value|expecting property name|unterminated string|missing required field|missing field|field missing|invalid messages|缺少必填|字段缺失|jsonl.*(?:invalid|error|decode|missing|format|格式|错误|解析))`)
	reNetTimeout   = regexp.MustCompile(`(?i)(timed out|readtimeout|connecttimeout|connectionerror|connection reset|max retries exceeded|failed to establish a new connection|could not resolve host|name or service not known|network is unreachable|unexpected eof|sslerror|failed to download|uv.*(?:timeout|failed to fetch))`)
	rePortInUse    = regexp.MustCompile(`(?i)(address already in use|errno 48|eaddrinuse|port is already in use|端口已被占用)`)
)

// Translate 将底层 stderr/traceback 或错误文本翻译为中文用户提示并保留原始详情。
func Translate(raw string) AppError {
	if strings.TrimSpace(raw) == "" {
		return New(CodeUnknown, "操作执行失败：未收到具体错误输出，请重试或导出诊断包排查。", raw)
	}

	switch {
	case rePortInUse.MatchString(raw):
		return New(
			CodePortInUse,
			"端口被占用：当前选择的本地 API 端口已被其他程序使用，请在设置或服务配置中更换端口（例如 8081 或 18080）后重试。",
			raw,
		)
	case reLlamaMissing.MatchString(raw):
		return New(
			CodeMissingLlamaCPP,
			"未找到 llama.cpp 转换工具：通用 GGUF 导出依赖 llama-quantize 与 convert_hf_to_gguf.py，请先运行 brew install llama.cpp 或在设置中指定本地 llama.cpp 目录。",
			raw,
		)
	case reMissingTransformers.MatchString(raw):
		return New(
			CodeMissingDependency,
			"依赖缺失：MLX 运行环境缺少 transformers，请先在「环境设置」中安装或修复 MLX 运行环境。",
			raw,
		)
	case reGGUFArch.MatchString(raw):
		return New(
			CodeGGUFUnsupportedArch,
			"当前模型架构不支持原生 --export-gguf 导出：原生快速路径仅支持 Llama / Mistral / Mixtral 的 F16 导出，请切换到 llama.cpp 通用转换路径并确保已安装转换依赖。",
			raw,
		)
	case reHFGated.MatchString(raw):
		return New(
			CodeHFAuthGated,
			"Hugging Face 鉴权失败（401/403 受限模型）：请先在浏览器打开该模型页面同意使用协议，然后在「环境设置」中填写有效的 HF Token 后重试。",
			raw,
		)
	case reMetalOOM.MatchString(raw):
		return New(
			CodeMetalOOM,
			"统一内存 / Metal 显存不足（OOM）：请降低 batch_size 或 max_seq_length，开启 grad_checkpoint，或先关闭其他占用大量内存的任务与应用后重试。",
			raw,
		)
	case reArchBad.MatchString(raw):
		return New(
			CodeUnsupportedArch,
			"当前设备不是 Apple Silicon（arm64）：MLX 仅支持搭载 M 系列芯片的 Mac，无法在 Intel Mac 或 x86_64 环境下运行训练与推理。",
			raw,
		)
	case reJSONLBad.MatchString(raw):
		msg := "JSONL 数据格式或编码错误：请确认文件为 UTF-8 编码、每行是合法 JSON，并包含 messages / text / prompt+completion 必填字段。"
		if lineNum := extractJSONLLineNumber(raw); lineNum != "" {
			msg = fmt.Sprintf("JSONL 数据格式或编码错误（第 %s 行）：请确认该行是合法 UTF-8 JSON 且包含 messages / text / prompt+completion 必填字段。", lineNum)
		}
		return New(CodeJSONLFormat, msg, raw)
	case reNetTimeout.MatchString(raw):
		return New(
			CodeNetworkTimeout,
			"网络或依赖下载超时：请检查网络连接，或在「环境设置」中切换至国内镜像源（hf-mirror.com 与清华 PyPI 镜像）后重试。",
			raw,
		)
	default:
		return New(
			CodeUnknown,
			"操作执行失败：发生未识别的错误，请展开“查看技术详情”核对原始输出，或导出诊断包排查。",
			raw,
		)
	}
}

func extractJSONLLineNumber(raw string) string {
	lines := strings.Split(raw, "\n")
	// 优先从包含 JSONDecodeError 的行提取（自底向上），避免误取 Python traceback 源码行号。
	for i := len(lines) - 1; i >= 0; i-- {
		lower := strings.ToLower(lines[i])
		if strings.Contains(lower, "jsondecodeerror") {
			if m := reLineNumber.FindStringSubmatch(lines[i]); len(m) == 2 {
				return m[1]
			}
		}
	}
	// 其次从包含 json / jsonl 的行提取（自底向上）。
	for i := len(lines) - 1; i >= 0; i-- {
		lower := strings.ToLower(lines[i])
		if strings.Contains(lower, "json") || strings.Contains(lower, "jsonl") {
			if m := reLineNumber.FindStringSubmatch(lines[i]); len(m) == 2 {
				return m[1]
			}
		}
	}
	// 兜底取最后一次匹配的 line <N>。
	matches := reLineNumber.FindAllStringSubmatch(raw, -1)
	if len(matches) > 0 && len(matches[len(matches)-1]) == 2 {
		return matches[len(matches)-1][1]
	}
	return ""
}
