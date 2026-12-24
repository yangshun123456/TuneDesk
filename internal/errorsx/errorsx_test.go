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
