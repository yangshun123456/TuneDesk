package errorsx

import (
	"strings"
	"testing"
)

func TestTranslateEightCategories(t *testing.T) {
	cases := []struct {
		name     string
		raw      string
		wantCode string
		wantHint string
	}{
		{
			name:     "non apple silicon",
			raw:      "RuntimeError: MLX only supports Apple Silicon (arm64); detected x86_64 Intel Mac",
			wantCode: CodeUnsupportedArch,
			wantHint: "Apple Silicon",
		},
		{
			name:     "uv network timeout",
			raw:      "error: Failed to download wheel from pypi.org: Connection timed out after 30s (ReadTimeout)",
			wantCode: CodeNetworkTimeout,
			wantHint: "镜像",
		},
		{
			name:     "hf gated 403",
			raw:      "huggingface_hub.utils._errors.GatedRepoError: 403 Client Error: Forbidden. Access to model meta-llama/Llama-3.2-3B-Instruct is restricted.",
			wantCode: CodeHFAuthGated,
			wantHint: "HF Token",
		},
		{
			name:     "jsonl parse error",
			raw:      "json.decoder.JSONDecodeError: Expecting value: line 14 column 1 (char 210) in train.jsonl",
			wantCode: CodeJSONLFormat,
			wantHint: "JSONL",
		},
		{
			name:     "metal oom",
			raw:      "RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)",
			wantCode: CodeMetalOOM,
			wantHint: "batch_size",
		},
		{
			name:     "native export gguf unsupported arch",
			raw:      "ValueError: mlx_lm.fuse --export-gguf does not support model type 'qwen2' yet",
			wantCode: CodeGGUFUnsupportedArch,
			wantHint: "llama.cpp",
		},
		{
			name:     "missing llama-quantize or convert script",
			raw:      "exec: \"llama-quantize\": executable file not found in $PATH (convert_hf_to_gguf.py missing)",
			wantCode: CodeMissingLlamaCPP,
			wantHint: "llama.cpp",
		},
		{
			name:     "port already in use",
			raw:      "OSError: [Errno 48] Address already in use: ('127.0.0.1', 8080)",
			wantCode: CodePortInUse,
			wantHint: "端口",
		},
		{
			name:     "missing transformers chinese message",
			raw:      "未安装 transformers：请先在「环境设置」中安装或修复 MLX 运行环境。",
			wantCode: CodeMissingDependency,
			wantHint: "transformers",
		},
		{
			name:     "missing transformers python import error",
			raw:      "ModuleNotFoundError: No module named 'transformers'",
			wantCode: CodeMissingDependency,
			wantHint: "环境设置",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			appErr := Translate(tc.raw)
			if appErr.Code == "" {
				t.Fatalf("Code must not be empty")
			}
			if appErr.Code != tc.wantCode {
				t.Fatalf("Code = %q, want %q (raw=%q)", appErr.Code, tc.wantCode, tc.raw)
			}
			if appErr.UserMessage == "" {
				t.Fatalf("UserMessage must not be empty")
			}
			if !strings.Contains(appErr.UserMessage, tc.wantHint) {
				t.Fatalf("UserMessage %q does not contain expected hint %q", appErr.UserMessage, tc.wantHint)
			}
			if appErr.RawDetail != tc.raw {
				t.Fatalf("RawDetail = %q, want %q", appErr.RawDetail, tc.raw)
			}
			if appErr.Error() != appErr.UserMessage {
				t.Fatalf("Error() = %q, want UserMessage %q", appErr.Error(), appErr.UserMessage)
			}
		})
	}
}

func TestTranslateUnknownAndNew(t *testing.T) {
	raw := "something unexpected happened inside worker"
	got := Translate(raw)
	if got.Code != CodeUnknown {
		t.Fatalf("Code = %q, want %q", got.Code, CodeUnknown)
	}
	if got.UserMessage == "" || got.RawDetail != raw {
		t.Fatalf("unexpected fallback AppError: %+v", got)
	}

	custom := New("custom_code", "请重试", "raw err")
	if custom.Code != "custom_code" || custom.UserMessage != "请重试" || custom.RawDetail != "raw err" {
		t.Fatalf("unexpected New() result: %+v", custom)
	}
}

func TestTranslateJSONLIncludesLineNumber(t *testing.T) {
	raw := "json.decoder.JSONDecodeError: Expecting property name: line 27 column 3"
	got := Translate(raw)
	if got.Code != CodeJSONLFormat {
		t.Fatalf("Code = %q, want %q", got.Code, CodeJSONLFormat)
	}
	if !strings.Contains(got.UserMessage, "27") {
		t.Fatalf("expected line number 27 in UserMessage: %q", got.UserMessage)
	}
}

func TestTranslateDisambiguatesJSONLAndX86InTimeouts(t *testing.T) {
	cases := []struct {
		name     string
		raw      string
		wantCode string
	}{
		{
			name:     "timeout downloading train.jsonl",
			raw:      "Connection timed out downloading train.jsonl",
			wantCode: CodeNetworkTimeout,
		},
		{
			name:     "file not found train.jsonl is not jsonl format error",
			raw:      "FileNotFoundError: [Errno 2] No such file or directory: 'train.jsonl'",
			wantCode: CodeUnknown,
		},
		{
			name:     "timeout downloading x86_64 wheel",
			raw:      "error: Failed to download foo-macosx_10_9_x86_64.whl: Connection timed out after 30s",
			wantCode: CodeNetworkTimeout,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := Translate(tc.raw)
			if got.Code != tc.wantCode {
				t.Fatalf("Code = %q, want %q (raw=%q)", got.Code, tc.wantCode, tc.raw)
			}
		})
	}
}

func TestTranslateJSONLTracebackPrefersDecodeErrorLine(t *testing.T) {
	raw := `Traceback (most recent call last):
  File "/app/loader.py", line 183, in load_jsonl
    row = json.loads(line)
json.decoder.JSONDecodeError: Expecting value: line 27 column 1 (char 512)`
	got := Translate(raw)
	if got.Code != CodeJSONLFormat {
		t.Fatalf("Code = %q, want %q", got.Code, CodeJSONLFormat)
	}
	if !strings.Contains(got.UserMessage, "第 27 行") {
		t.Fatalf("expected line 27 in UserMessage, got %q", got.UserMessage)
	}
	if strings.Contains(got.UserMessage, "183") {
		t.Fatalf("should not pick traceback source line 183, got %q", got.UserMessage)
	}
}

func TestTranslateForOSWindowsAllowsX86_64(t *testing.T) {
	winErr := TranslateForOS("windows", "detected x86_64")
	if winErr.Code == CodeUnsupportedArch {
		t.Fatalf("expected Windows to allow x86_64, got %+v", winErr)
	}

	darwinErr := TranslateForOS("darwin", "detected x86_64 Intel Mac")
	if darwinErr.Code != CodeUnsupportedArch {
		t.Fatalf("expected darwin to reject x86_64 Intel Mac with %q, got %+v", CodeUnsupportedArch, darwinErr)
	}
}

func TestTranslateForOSWindowsMessages(t *testing.T) {
	cases := []struct {
		name        string
		raw         string
		wantCode    string
		wantHints   []string
		forbidHints []string
	}{
		{
			name:        "windows missing llama.cpp",
			raw:         `exec: "llama-quantize.exe": executable file not found in %PATH% (convert_hf_to_gguf.py missing)`,
			wantCode:    CodeMissingLlamaCPP,
			wantHints:   []string{"llama.cpp", "Windows", "设置", "指定"},
			forbidHints: []string{"brew install"},
		},
		{
			name:      "windows port in use WSAEADDRINUSE",
			raw:       "bind failed: WSAEADDRINUSE on 127.0.0.1:8080",
			wantCode:  CodePortInUse,
			wantHints: []string{"端口"},
		},
		{
			name:      "windows port in use WinError 10048",
			raw:       "OSError: [WinError 10048] Only one usage of each socket address (protocol/network address/port) is normally permitted",
			wantCode:  CodePortInUse,
			wantHints: []string{"端口"},
		},
		{
			name:      "windows cuda oom",
			raw:       "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
			wantCode:  CodeMetalOOM,
			wantHints: []string{"显存", "VRAM"},
		},
		{
			name:      "windows torch OutOfMemoryError",
			raw:       "torch.OutOfMemoryError: Allocation on device 0 would exceed allowed memory",
			wantCode:  CodeMetalOOM,
			wantHints: []string{"显存", "VRAM"},
		},
		{
			name:      "windows directml allocation failure",
			raw:       "RuntimeError: DirectML allocation failed while allocating tensor buffer",
			wantCode:  CodeMetalOOM,
			wantHints: []string{"显存", "VRAM"},
		},
		{
			name:      "windows dll missing WinError 126",
			raw:       "OSError: [WinError 126] The specified module could not be found.",
			wantCode:  CodeDLLMissing,
			wantHints: []string{"DLL", "Visual C++"},
		},
		{
			name:      "windows dll load failed",
			raw:       "ImportError: DLL load failed while importing _C: The specified module could not be found.",
			wantCode:  CodeDLLMissing,
			wantHints: []string{"DLL"},
		},
		{
			name:      "windows missing c10.dll",
			raw:       `OSError: Error loading "C:\env\Lib\site-packages\torch\lib\c10.dll" or one of its dependencies.`,
			wantCode:  CodeDLLMissing,
			wantHints: []string{"DLL"},
		},
		{
			name:      "windows directml privateuseone unsupported",
			raw:       "NotImplementedError: The operator 'aten::foo' is not currently implemented for the privateuseone backend",
			wantCode:  CodeDirectMLUnsupported,
			wantHints: []string{"DirectML"},
		},
		{
			name:      "windows not implemented on dml",
			raw:       "NotImplementedError: fused attention is not supported on DML",
			wantCode:  CodeDirectMLUnsupported,
			wantHints: []string{"DirectML"},
		},
		{
			name:      "windows hsa status error",
			raw:       "RuntimeError: HSA status error: GPU fault detected",
			wantCode:  CodeDirectMLUnsupported,
			wantHints: []string{"DirectML"},
		},
		{
			name:      "windows cuda driver insufficient",
			raw:       "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
			wantCode:  CodeCUDAOrDriverError,
			wantHints: []string{"CUDA", "驱动"},
		},
		{
			name:      "windows cuda no kernel image",
			raw:       "RuntimeError: CUDA error: no kernel image is available for execution on the device",
			wantCode:  CodeCUDAOrDriverError,
			wantHints: []string{"CUDA", "驱动"},
		},
		{
			name:      "windows pytorch found no nvidia driver",
			raw:       "AssertionError: Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver",
			wantCode:  CodeCUDAOrDriverError,
			wantHints: []string{"CUDA", "驱动"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := TranslateForOS("windows", tc.raw)
			if got.Code != tc.wantCode {
				t.Fatalf("Code = %q, want %q (raw=%q)", got.Code, tc.wantCode, tc.raw)
			}
			if got.RawDetail != tc.raw {
				t.Fatalf("RawDetail = %q, want %q", got.RawDetail, tc.raw)
			}
			for _, hint := range tc.wantHints {
				if !strings.Contains(got.UserMessage, hint) {
					t.Fatalf("UserMessage %q missing hint %q", got.UserMessage, hint)
				}
			}
			for _, forbid := range tc.forbidHints {
				if strings.Contains(got.UserMessage, forbid) {
					t.Fatalf("UserMessage %q must not contain %q", got.UserMessage, forbid)
				}
			}
		})
	}
}

func TestTranslateForOSDarwinPreservesMessages(t *testing.T) {
	llamaErr := TranslateForOS("darwin", `exec: "llama-quantize": executable file not found in $PATH`)
	if llamaErr.Code != CodeMissingLlamaCPP || !strings.Contains(llamaErr.UserMessage, "brew install llama.cpp") {
		t.Fatalf("unexpected darwin llama.cpp error: %+v", llamaErr)
	}
	oomErr := TranslateForOS("darwin", "[METAL] Insufficient Memory")
	if oomErr.Code != CodeMetalOOM || !strings.Contains(oomErr.UserMessage, "统一内存 / Metal 显存不足") {
		t.Fatalf("unexpected darwin OOM error: %+v", oomErr)
	}
}

func TestTranslateNetworkTimeoutContextualHints(t *testing.T) {
	cases := []struct {
		name        string
		goos        string
		raw         string
		wantHints   []string
		forbidHints []string
	}{
		{
			name:        "uv python download from github",
			goos:        "windows",
			raw:         "error: Failed to download https://github.com/astral-sh/python-build-standalone/releases/download/20250101/cpython-3.12.tar.gz: timed out",
			wantHints:   []string{"Python 下载镜像", "GitHub"},
			forbidHints: []string{"切换至国内镜像源（hf-mirror.com 与清华 PyPI 镜像）"},
		},
		{
			name:        "official pypi timeout on windows",
			goos:        "windows",
			raw:         "error: Failed to fetch: https://files.pythonhosted.org/packages/torch_directml-0.2.5.whl (ReadTimeout)",
			wantHints:   []string{"官方源", "PyTorch Wheel 索引源", "镜像"},
			forbidHints: []string{"hf-mirror.com 与清华 PyPI 镜像"},
		},
		{
			name:        "domestic tsinghua mirror still timed out",
			goos:        "windows",
			raw:         "执行: uv.exe pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple torch-directml\nerror: Failed to download from pypi.tuna.tsinghua.edu.cn: Connection reset",
			wantHints:   []string{"国内镜像", "代理", "原始技术详情"},
			forbidHints: []string{"切换至国内镜像源"},
		},
		{
			name:        "generic timeout keeps neutral mirror guidance",
			goos:        "windows",
			raw:         "Connection timed out after 30s",
			wantHints:   []string{"原始技术详情", "国内镜像", "代理"},
			forbidHints: []string{"或在「环境设置」中切换至国内镜像源（hf-mirror.com 与清华 PyPI 镜像）后重试"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := TranslateForOS(tc.goos, tc.raw)
			if got.Code != CodeNetworkTimeout {
				t.Fatalf("Code = %q, want %q", got.Code, CodeNetworkTimeout)
			}
			for _, hint := range tc.wantHints {
				if !strings.Contains(got.UserMessage, hint) {
					t.Fatalf("UserMessage %q missing hint %q", got.UserMessage, hint)
				}
			}
			for _, forbid := range tc.forbidHints {
				if strings.Contains(got.UserMessage, forbid) {
					t.Fatalf("UserMessage %q must not contain %q", got.UserMessage, forbid)
				}
			}
		})
	}
}
