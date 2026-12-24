package export

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"text/template"

	"mlx-workbench/internal/errorsx"
)

func TestBuildPlan_Routes(t *testing.T) {
	const baseSize = int64(4 * 1024 * 1024 * 1024) // 4 GiB

	tests := []struct {
		name              string
		modelType         string
		quantBits         int
		target            TargetFormat
		wantRoute         string
		wantDequant       bool
		wantNeedsLlama    bool
		wantNeedsGGUFVenv bool
	}{
		{
			name:              "llama f16 unquantized uses native_f16",
			modelType:         "llama",
			quantBits:         0,
			target:            TargetF16,
			wantRoute:         RouteNativeF16,
			wantDequant:       false,
			wantNeedsLlama:    false,
			wantNeedsGGUFVenv: false,
		},
		{
			name:              "llama f16 quantized uses native_f16 with dequantize",
			modelType:         "LLAMA",
			quantBits:         4,
			target:            TargetFormat(" F16 "),
			wantRoute:         RouteNativeF16,
			wantDequant:       true,
			wantNeedsLlama:    false,
			wantNeedsGGUFVenv: false,
		},
		{
			name:              "mistral f16 uses native_f16",
			modelType:         "mistral",
			quantBits:         0,
			target:            TargetF16,
			wantRoute:         RouteNativeF16,
			wantDequant:       false,
			wantNeedsLlama:    false,
			wantNeedsGGUFVenv: false,
		},
		{
			name:              "mixtral f16 uses native_f16",
			modelType:         "mixtral",
			quantBits:         0,
			target:            TargetF16,
			wantRoute:         RouteNativeF16,
			wantDequant:       false,
			wantNeedsLlama:    false,
			wantNeedsGGUFVenv: false,
		},
		{
			name:              "llama q4_k_m uses llama_cpp",
			modelType:         "llama",
			quantBits:         4,
			target:            TargetQ4KM,
			wantRoute:         RouteLlamaCPP,
			wantDequant:       true,
			wantNeedsLlama:    true,
			wantNeedsGGUFVenv: true,
		},
		{
			name:              "qwen2 f16 uses llama_cpp",
			modelType:         "qwen2",
			quantBits:         4,
			target:            TargetF16,
			wantRoute:         RouteLlamaCPP,
			wantDequant:       true,
			wantNeedsLlama:    true,
			wantNeedsGGUFVenv: true,
		},
		{
			name:              "gemma2 q8_0 uses llama_cpp",
			modelType:         "gemma2",
			quantBits:         8,
			target:            TargetQ80,
			wantRoute:         RouteLlamaCPP,
			wantDequant:       true,
			wantNeedsLlama:    true,
			wantNeedsGGUFVenv: true,
		},
		{
			name:              "phi3 q5_k_m uses llama_cpp",
			modelType:         "phi3",
			quantBits:         0,
			target:            TargetQ5KM,
			wantRoute:         RouteLlamaCPP,
			wantDequant:       false,
			wantNeedsLlama:    true,
			wantNeedsGGUFVenv: true,
		},
		{
			name:              "deepseek q4_0 uses llama_cpp",
			modelType:         "deepseek",
			quantBits:         4,
			target:            TargetQ40,
			wantRoute:         RouteLlamaCPP,
			wantDequant:       true,
			wantNeedsLlama:    true,
			wantNeedsGGUFVenv: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plan := BuildPlan(tc.modelType, tc.quantBits, baseSize, tc.target, true, true)
			if plan.Route != tc.wantRoute {
				t.Fatalf("Route = %q, want %q", plan.Route, tc.wantRoute)
			}
			if plan.NeedsDequantize != tc.wantDequant {
				t.Fatalf("NeedsDequantize = %v, want %v", plan.NeedsDequantize, tc.wantDequant)
			}
			if plan.NeedsLlamaCPP != tc.wantNeedsLlama {
				t.Fatalf("NeedsLlamaCPP = %v, want %v", plan.NeedsLlamaCPP, tc.wantNeedsLlama)
			}
			if plan.NeedsGGUFVenv != tc.wantNeedsGGUFVenv {
				t.Fatalf("NeedsGGUFVenv = %v, want %v", plan.NeedsGGUFVenv, tc.wantNeedsGGUFVenv)
			}
			if plan.PeakDiskBytes <= 0 || plan.EstFinalBytes <= 0 || plan.EstTempBytes <= 0 {
				t.Fatalf("expected positive disk estimates, got %+v", plan)
			}
			if plan.PeakDiskBytes != plan.EstTempBytes+plan.EstFinalBytes {
				t.Fatalf("PeakDiskBytes (%d) != EstTempBytes (%d) + EstFinalBytes (%d)", plan.PeakDiskBytes, plan.EstTempBytes, plan.EstFinalBytes)
			}
		})
	}
}

func TestBuildPlan_QuantizedBasePeakEstimation(t *testing.T) {
	const gib = int64(1024 * 1024 * 1024)
	baseSize := 4 * gib // 4-bit 4 GiB -> ~16 GiB FP16

	planLlamaF16 := BuildPlan("llama", 4, baseSize, TargetF16, true, true)
	if !planLlamaF16.NeedsDequantize {
		t.Fatalf("expected NeedsDequantize=true for 4-bit llama")
	}
	if planLlamaF16.EstFinalBytes < 16*gib {
		t.Fatalf("expected 4-bit llama F16 EstFinalBytes >= 16 GiB, got %d", planLlamaF16.EstFinalBytes)
	}
	if planLlamaF16.PeakDiskBytes < 32*gib {
		t.Fatalf("expected 4-bit llama F16 PeakDiskBytes >= 32 GiB, got %d", planLlamaF16.PeakDiskBytes)
	}

	planQwenQ4 := BuildPlan("qwen2", 4, baseSize, TargetQ4KM, true, true)
	if !planQwenQ4.NeedsDequantize {
		t.Fatalf("expected NeedsDequantize=true for 4-bit qwen2")
	}
	if planQwenQ4.EstTempBytes < 32*gib {
		t.Fatalf("expected 4-bit qwen2 q4_k_m EstTempBytes >= 32 GiB (HF FP16 + F16 GGUF), got %d", planQwenQ4.EstTempBytes)
	}
	if planQwenQ4.PeakDiskBytes <= planQwenQ4.EstTempBytes {
		t.Fatalf("expected PeakDiskBytes (%d) > EstTempBytes (%d)", planQwenQ4.PeakDiskBytes, planQwenQ4.EstTempBytes)
	}
	if len(planQwenQ4.Warnings) == 0 {
		t.Fatalf("expected warnings for quantized qwen2 llama_cpp export")
	}
	joined := strings.Join(planQwenQ4.Warnings, "\n")
	if !strings.Contains(joined, "反量化") || !strings.Contains(joined, "FP16") {
		t.Fatalf("expected dequantize FP16 warning, got %q", joined)
	}

	planGemma8 := BuildPlan("gemma2", 8, baseSize, TargetQ80, true, true)
	if !planGemma8.NeedsDequantize {
		t.Fatalf("expected NeedsDequantize=true for 8-bit gemma2")
	}
	if planGemma8.EstTempBytes < 16*gib {
		t.Fatalf("expected 8-bit gemma2 q8_0 EstTempBytes >= 16 GiB, got %d", planGemma8.EstTempBytes)
	}
	if planGemma8.PeakDiskBytes >= planQwenQ4.PeakDiskBytes {
		t.Fatalf("expected 8-bit peak (%d) < 4-bit peak (%d) for same disk size", planGemma8.PeakDiskBytes, planQwenQ4.PeakDiskBytes)
	}
}

func TestBuildPlan_MissingDependencyWarnings(t *testing.T) {
	const baseSize = int64(2 * 1024 * 1024 * 1024)

	nativePlan := BuildPlan("llama", 0, baseSize, TargetF16, false, false)
	for _, w := range nativePlan.Warnings {
		if strings.Contains(w, "llama.cpp") || strings.Contains(w, "gguf-venv") {
			t.Fatalf("native_f16 should not warn about missing llama.cpp or gguf-venv, got %q", w)
		}
	}

	cppPlan := BuildPlan("qwen2", 0, baseSize, TargetQ4KM, false, false)
	joined := strings.Join(cppPlan.Warnings, "\n")
	if !strings.Contains(joined, "llama.cpp") {
		t.Fatalf("expected warning mentioning llama.cpp, got %q", joined)
	}
	if !strings.Contains(joined, "gguf-venv") {
		t.Fatalf("expected warning mentioning gguf-venv, got %q", joined)
	}
}

func TestCheckDiskSpace(t *testing.T) {
	const gib = int64(1024 * 1024 * 1024)

	// 刚好满足 10% 安全缓冲
	if err := CheckDiskSpace(22*gib, 20*gib); err != nil {
		t.Fatalf("expected nil when free == peak * 1.1, got %v", err)
	}

	// 差 1 字节
	err := CheckDiskSpace(22*gib-1, 20*gib)
	if err == nil {
		t.Fatalf("expected error when 1 byte below 10%% safety buffer")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if appErr.Code != CodeInsufficientDisk {
		t.Fatalf("Code = %q, want %q", appErr.Code, CodeInsufficientDisk)
	}

	// 明显不足时验证 GB 数值和中文文案
	err = CheckDiskSpace(10*gib, 20*gib)
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	for _, want := range []string{"预计需要", "22.0 GB", "当前剩余", "10.0 GB"} {
		if !strings.Contains(appErr.UserMessage, want) {
			t.Fatalf("UserMessage %q missing %q", appErr.UserMessage, want)
		}
	}

	// 零或负数峰值直接放行
	if err := CheckDiskSpace(0, 0); err != nil {
		t.Fatalf("expected nil when peakBytes == 0, got %v", err)
	}
}

func TestBuildModelfile(t *testing.T) {
	ggufPath := "/Users/test/Library/Application Support/MLXWorkbench/exports/my-model.gguf"

	tests := []struct {
		name         string
		modelType    string
		systemPrompt string
		wantContains []string
		wantAbsent   []string
	}{
		{
			name:         "qwen2 with system prompt",
			modelType:    "qwen2",
			systemPrompt: "你是严谨的中文技术助手。",
			wantContains: []string{
				`FROM "` + ggufPath + `"`,
				"<|im_start|>",
				"<|im_end|>",
				`SYSTEM """`,
				"你是严谨的中文技术助手。",
				"PARAMETER temperature",
			},
		},
		{
			name:         "llama without system prompt",
			modelType:    "llama",
			systemPrompt: "   ",
			wantContains: []string{
				`FROM "` + ggufPath + `"`,
				"<|eot_id|>",
				"PARAMETER temperature",
			},
			wantAbsent: []string{"SYSTEM "},
		},
		{
			name:         "gemma2 family",
			modelType:    "gemma2",
			systemPrompt: "",
			wantContains: []string{
				`FROM "` + ggufPath + `"`,
				"<end_of_turn>",
			},
			wantAbsent: []string{"SYSTEM "},
		},
		{
			name:         "deepseek family",
			modelType:    "deepseek_v2",
			systemPrompt: `包含 """ 三引号提示`,
			wantContains: []string{
				`FROM "` + ggufPath + `"`,
				"DeepSeek",
				`SYSTEM """`,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := BuildModelfile(ggufPath, tc.modelType, tc.systemPrompt)
			for _, sub := range tc.wantContains {
				if !strings.Contains(got, sub) {
					t.Fatalf("Modelfile missing %q:\n%s", sub, got)
				}
			}
			for _, sub := range tc.wantAbsent {
				if strings.Contains(got, sub) {
					t.Fatalf("Modelfile unexpectedly contains %q:\n%s", sub, got)
				}
			}
		})
	}
}

func extractTemplateBody(t *testing.T, modelfile string) string {
	t.Helper()
	const startMarker = "TEMPLATE \"\"\""
	const endMarker = "\"\"\"\n"
	start := strings.Index(modelfile, startMarker)
	if start < 0 {
		t.Fatalf("missing TEMPLATE block in:\n%s", modelfile)
	}
	rest := modelfile[start+len(startMarker):]
	end := strings.Index(rest, endMarker)
	if end < 0 {
		t.Fatalf("unterminated TEMPLATE block in:\n%s", modelfile)
	}
	return rest[:end]
}

func TestBuildModelfile_GemmaAndMistralTemplates(t *testing.T) {
	type msg struct{ Role, Content string }
	type tplData struct {
		System   string
		Messages []msg
	}
	data := tplData{
		System: "SYS-PROMPT",
		Messages: []msg{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: "hello"},
			{Role: "user", Content: "bye"},
		},
	}

	// Gemma：模板引用 .System 一次，且仅在首条 user 轮次前渲染一次
	gemmaMF := BuildModelfile("/tmp/gemma.gguf", "gemma2", "SYS-PROMPT")
	gemmaTpl := extractTemplateBody(t, gemmaMF)
	if got := strings.Count(gemmaTpl, ".System"); got != 1 {
		t.Fatalf("gemma template should reference .System once, got %d:\n%s", got, gemmaTpl)
	}
	tmpl, err := template.New("gemma").Parse(gemmaTpl)
	if err != nil {
		t.Fatalf("parse gemma template failed: %v\n%s", err, gemmaTpl)
	}
	var gemmaOut bytes.Buffer
	if err := tmpl.Execute(&gemmaOut, data); err != nil {
		t.Fatalf("execute gemma template failed: %v", err)
	}
	if got := strings.Count(gemmaOut.String(), "SYS-PROMPT"); got != 1 {
		t.Fatalf("expected SYS-PROMPT rendered once in gemma output, got %d:\n%s", got, gemmaOut.String())
	}
	if !strings.Contains(gemmaOut.String(), "<start_of_turn>user\nSYS-PROMPT\n\nhi<end_of_turn>") {
		t.Fatalf("unexpected gemma rendered output:\n%s", gemmaOut.String())
	}

	// Mistral / Mixtral：模板内仅一对 [INST] / [/INST]，渲染结果无嵌套 [INST]
	for _, mt := range []string{"mistral", "mixtral"} {
		t.Run(mt, func(t *testing.T) {
			mf := BuildModelfile("/tmp/"+mt+".gguf", mt, "SYS-PROMPT")
			tplBody := extractTemplateBody(t, mf)
			if openCount, closeCount := strings.Count(tplBody, "[INST]"), strings.Count(tplBody, "[/INST]"); openCount != 1 || closeCount != 1 {
				t.Fatalf("%s template expected 1 [INST] and 1 [/INST], got %d/%d:\n%s", mt, openCount, closeCount, tplBody)
			}
			mTmpl, err := template.New(mt).Parse(tplBody)
			if err != nil {
				t.Fatalf("parse %s template failed: %v\n%s", mt, err, tplBody)
			}
			var out bytes.Buffer
			if err := mTmpl.Execute(&out, data); err != nil {
				t.Fatalf("execute %s template failed: %v", mt, err)
			}
			rendered := out.String()
			if got := strings.Count(rendered, "SYS-PROMPT"); got != 1 {
				t.Fatalf("%s expected SYS-PROMPT rendered once, got %d:\n%s", mt, got, rendered)
			}
			if openCount, closeCount := strings.Count(rendered, "[INST]"), strings.Count(rendered, "[/INST]"); openCount != 2 || closeCount != 2 {
				t.Fatalf("%s rendered expected 2 balanced [INST]/[/INST] pairs, got %d/%d:\n%s", mt, openCount, closeCount, rendered)
			}
			if !strings.HasPrefix(rendered, "[INST] SYS-PROMPT\n\nhi [/INST]") {
				t.Fatalf("%s unexpected rendered output:\n%s", mt, rendered)
			}
		})
	}
}
