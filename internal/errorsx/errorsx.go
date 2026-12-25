package errorsx

import (
	"fmt"
	"regexp"
	"runtime"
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
	CodeCUDAOrDriverError   = "cuda_driver_error"
	CodeDirectMLUnsupported = "directml_unsupported"
	CodeDLLMissing          = "dll_missing"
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
	reLineNumber          = regexp.MustCompile(`(?i)(?:line|lineno|第)\s*(\d+)`)
	reMetalOOM            = regexp.MustCompile(`(?i)(out of memory|torch\.outofmemoryerror|kiorreturnoutofmemory|kiogpucommandbuffercallbackerroroutofmemory|insufficient memory|cannot allocate memory|memoryerror|working_set_size|\[metal\].*(?:memory|alloc|buffer|oom)|gpu.*out of memory|directml.*(?:alloc(?:at(?:e|ion))?\s*fail|failed\s+to\s+alloc|could\s+not\s+alloc|insufficient\s+memory|out\s+of\s+memory|not\s+enough\s+memory)|dml.*(?:alloc(?:at(?:e|ion))?\s*fail|failed\s+to\s+alloc|out\s+of\s+memory|insufficient\s+memory)|cudaerror.*memory|cublas_status_alloc_failed|hip\s*out\s*of\s*memory|e_outofmemory|\boom\b)`)
	reGGUFArch            = regexp.MustCompile(`(?i)(export[-_]gguf|gguf).*(not support|unsupported|does not support|only supports|not implemented)|(not support|unsupported|does not support).*(export[-_]gguf|gguf)`)
	reLlamaMissing        = regexp.MustCompile(`(?i)(llama-quantize|convert_hf_to_gguf(?:\.py)?).*(not found|no such file|missing|cannot find|找不到|不存在)|(not found|no such file|missing|cannot find|找不到|不存在).*(llama-quantize|convert_hf_to_gguf(?:\.py)?)`)
	reMissingTransformers = regexp.MustCompile(`(?i)(?:no module named ['"]?transformers['"]?|未安装\s*transformers)`)
	reDLLMissing          = regexp.MustCompile(`(?i)(winerror\s*126|dll\s+load\s+failed|c10\.dll|vcruntime140(?:_1)?\.dll|msvcp140(?:_1)?\.dll|torch_python\.dll|cublas(?:lt)?64_\d*\.dll|cudart64_\d*\.dll)`)
	reDirectMLUnsupported = regexp.MustCompile(`(?i)(privateuseone|privateuse1|notimplementederror.*(?:dml|directml)|(?:dml|directml).*notimplementederror|hsa[_\s]+status[_\s]+error|directml.*(?:not support|unsupported|not implemented))`)
	reCUDAOrDriverError   = regexp.MustCompile(`(?i)(cuda driver version is insufficient|cudaerrorinsufficientdriver|no kernel image|torch not compiled with cuda enabled|cudaerrorinvaliddevice|found no nvidia driver(?: on your system)?|nvidia-smi.*failed|nvidia driver.*(?:too old|insufficient|not found)|cuda runtime.*version.*mismatch)`)
	reHFGated             = regexp.MustCompile(`(?i)(gatedrepoerror|gated repo|cannot access gated|access to model.*restricted|\b401\b.*(?:unauthorized|client error|huggingface|hf|repo|model)|\b403\b.*(?:forbidden|client error|restricted|huggingface|hf|repo|model)|unauthorized.*huggingface|forbidden.*model)`)
	reArchBad             = regexp.MustCompile(`(?i)(only supports apple silicon|not apple silicon|apple silicon required|arm64 required|incompatible architecture|intel mac|unsupported arch|非\s*apple\s*silicon|(?:detected|running on|unsupported|incompatible).*x86_64|x86_64.*(?:not support|unsupported|incompatible))`)
	reJSONLBad            = regexp.MustCompile(`(?i)(jsondecodeerror|unicodedecodeerror|invalid json|expecting value|expecting property name|unterminated string|missing required field|missing field|field missing|invalid messages|缺少必填|字段缺失|jsonl.*(?:invalid|error|decode|missing|format|格式|错误|解析))`)
	reNetTimeout          = regexp.MustCompile(`(?i)(timed out|readtimeout|connecttimeout|connectionerror|connection reset|max retries exceeded|failed to establish a new connection|could not resolve host|name or service not known|network is unreachable|unexpected eof|sslerror|failed to download|uv.*(?:timeout|failed to fetch))`)
	rePortInUse           = regexp.MustCompile(`(?i)(address already in use|errno 48|eaddrinuse|wsaeaddrinuse|(?:winerror|errno|error|socket|wsa)\s*[:=#]?\s*10048|only one usage of each socket address|port is already in use|端口已被占用)`)
)

// Translate 将底层 stderr/traceback 或错误文本按当前操作系统翻译为中文用户提示并保留原始详情。
func Translate(raw string) AppError {
	return TranslateForOS(runtime.GOOS, raw)
}

// TranslateForOS 按目标操作系统（如 "darwin"、"windows"）将错误文本翻译为中文用户提示并保留原始详情。
func TranslateForOS(goos, raw string) AppError {
	if strings.TrimSpace(raw) == "" {
		return New(CodeUnknown, "操作执行失败：未收到具体错误输出，请重试或导出诊断包排查。", raw)
	}
	isWindows := strings.EqualFold(goos, "windows")

	switch {
	case rePortInUse.MatchString(raw):
		return New(
			CodePortInUse,
			"端口被占用：当前选择的本地 API 端口已被其他程序使用，请在设置或服务配置中更换端口（例如 8081 或 18080）后重试。",
			raw,
		)
	case reLlamaMissing.MatchString(raw):
		msg := "未找到 llama.cpp 转换工具：通用 GGUF 导出依赖 llama-quantize 与 convert_hf_to_gguf.py，请先运行 brew install llama.cpp 或在设置中指定本地 llama.cpp 目录。"
		if isWindows {
			msg = "未找到 llama.cpp 转换工具：通用 GGUF 导出依赖 Windows 版 llama.cpp（llama-quantize.exe 与 convert_hf_to_gguf.py），请下载官方 llama.cpp Windows 发行包并在设置中指定本地 llama.cpp 目录。"
		}
		return New(CodeMissingLlamaCPP, msg, raw)
	case reDLLMissing.MatchString(raw):
		return New(
			CodeDLLMissing,
			"Windows 运行库 / DLL 缺失（如 WinError 126 / c10.dll）：请安装或修复 Microsoft Visual C++ 2015-2022 Redistributable (x64)，若使用 NVIDIA GPU 请同时检查 CUDA 运行库，或在「环境设置」中重新修复 Python 训练环境。",
			raw,
		)
	case reMissingTransformers.MatchString(raw):
		msg := "依赖缺失：MLX 运行环境缺少 transformers，请先在「环境设置」中安装或修复 MLX 运行环境。"
		if isWindows {
			msg = "依赖缺失：Python 运行环境缺少 transformers，请先在「环境设置」中安装或修复运行环境。"
		}
		return New(CodeMissingDependency, msg, raw)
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
		msg := "统一内存 / Metal 显存不足（OOM）：请降低 batch_size 或 max_seq_length，开启 grad_checkpoint，或先关闭其他占用大量内存的任务与应用后重试。"
		if isWindows {
			msg = "显存（VRAM）/ 内存不足（OOM）：请降低 batch_size 或 max_seq_length，开启 grad_checkpoint，改用更小模型或 QLoRA 4-bit，或先关闭其他占用显存/内存的应用后重试。"
		}
		return New(CodeMetalOOM, msg, raw)
	case reDirectMLUnsupported.MatchString(raw):
		return New(
			CodeDirectMLUnsupported,
			"当前 DirectML / AMD 后端不支持该算子或操作：请切换到 CPU 模式或关闭不兼容特性（如 4-bit 量化、Flash Attention 等），或更新显卡驱动与 PyTorch/DirectML 组件后重试。",
			raw,
		)
	case reCUDAOrDriverError.MatchString(raw):
		return New(
			CodeCUDAOrDriverError,
			"CUDA 驱动或架构不兼容：请更新 NVIDIA 显卡驱动至支持当前 PyTorch CUDA 版本的最新版，或在「环境设置」中切换至匹配的 CUDA/CPU 训练后端后重试。",
			raw,
		)
	case !isWindows && reArchBad.MatchString(raw):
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
			formatNetworkTimeoutMessage(isWindows, raw),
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

func formatNetworkTimeoutMessage(isWindows bool, raw string) string {
	lower := strings.ToLower(raw)
	switch {
	case strings.Contains(lower, "python-build-standalone") || strings.Contains(lower, "github.com"):
		return "Python 运行时或 GitHub 资源下载超时：uv 默认从 GitHub 拉取 Python，国内网络可能受限。请在向导或「环境设置」中填写「Python 下载镜像」（如淘宝或南大镜像），或检查代理后重试。"
	case strings.Contains(lower, "pypi.org") ||
		strings.Contains(lower, "files.pythonhosted.org") ||
		strings.Contains(lower, "download.pytorch.org") ||
		strings.Contains(lower, "repo.radeon.com") ||
		strings.Contains(lower, "huggingface.co"):
		if isWindows {
			return "海外官方源依赖下载超时：当前正在访问海外官方源（如 PyPI / PyTorch / ROCm / Hugging Face）。DirectML 可在「PyTorch Wheel 索引源」填入清华源或切换至清华镜像；其他 GPU 后端请检查代理或填写自定义镜像后重试。"
		}
		return "海外官方源依赖下载超时：当前正在访问海外官方源（如 PyPI / Hugging Face）。请在向导或「环境设置」中切换至国内镜像源（hf-mirror.com 与清华 PyPI 镜像），或检查代理后重试。"
	case strings.Contains(lower, "hf-mirror.com") ||
		strings.Contains(lower, "tuna.tsinghua.edu.cn") ||
		strings.Contains(lower, "npmmirror.com") ||
		strings.Contains(lower, "mirror.nju.edu.cn"):
		return "网络或国内镜像下载超时：当前已在访问国内镜像源，但连接仍超时或被中断。请展开“查看原始技术详情”确认具体失败地址，并检查本机代理、防火墙或稍后重试。"
	default:
		return "网络或依赖下载超时：请展开“查看原始技术详情”确认失败地址；若当前使用官方源，可切换至国内镜像源（如 hf-mirror.com、清华 PyPI 或 Python 下载镜像）；若已启用国内镜像仍失败，请检查代理、防火墙或稍后重试。"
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
