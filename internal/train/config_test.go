package train

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

const model7B4BitBytes int64 = 4509715660 // ~4.2 GiB

func TestRecommendPreset16GB7B4Bit(t *testing.T) {
	cons := RecommendPreset("conservative", 16.0, 4, model7B4BitBytes, 200)
	bal := RecommendPreset("balanced", 16.0, 4, model7B4BitBytes, 200)
	qual := RecommendPreset("quality", 16.0, 4, model7B4BitBytes, 200)

	if bal.Mode != "qlora" {
		t.Errorf("expected qlora mode for 4-bit quantized model, got %q", bal.Mode)
	}
	if !bal.GradCheckpoint {
		t.Errorf("expected GradCheckpoint=true on 16GB balanced preset")
	}
	if bal.BatchSize < 1 || bal.BatchSize > 2 {
		t.Errorf("unexpected batch_size=%d for 16GB balanced preset", bal.BatchSize)
	}
	if bal.MaxSeqLength < 1024 || bal.MaxSeqLength > 2048 {
		t.Errorf("unexpected max_seq_length=%d for 16GB balanced preset", bal.MaxSeqLength)
	}
	if bal.Iters <= 0 || bal.StepsPerReport <= 0 || bal.StepsPerEval <= 0 || bal.SaveEvery <= 0 || bal.ValBatches <= 0 {
		t.Errorf("expected positive step/iter settings, got %+v", bal)
	}
	if !(cons.Iters <= bal.Iters && bal.Iters <= qual.Iters) {
		t.Errorf("expected iters ordering conservative <= balanced <= quality, got %d / %d / %d", cons.Iters, bal.Iters, qual.Iters)
	}
	if bal.LoRARank <= 0 || bal.LoRAScale <= 0 || bal.LearningRate <= 0 {
		t.Errorf("expected positive LoRA/LR fields, got %+v", bal)
	}

	est := EstimateMemory(bal, model7B4BitBytes, 4, 16.0)
	if est.Level != "ok" {
		t.Errorf("expected balanced preset on 16GB 7B 4bit to fit as ok, got level=%q ratio=%.2f (%.2f-%.2f GB)", est.Level, est.UsageRatio, est.MinGB, est.MaxGB)
	}
	if est.MinGB <= 0 || est.MaxGB < est.MinGB {
		t.Errorf("invalid memory range: min=%.2f max=%.2f", est.MinGB, est.MaxGB)
	}

	// 非量化底座应推荐 lora 而非 qlora。
	fp16 := RecommendPreset("balanced", 32.0, 0, 14*1024*1024*1024, 100)
	if fp16.Mode != "lora" {
		t.Errorf("expected lora mode for non-quantized model, got %q", fp16.Mode)
	}
}

func TestEstimateMemoryEscalates(t *testing.T) {
	base := RecommendPreset("balanced", 16.0, 4, model7B4BitBytes, 200)
	baseEst := EstimateMemory(base, model7B4BitBytes, 4, 16.0)

	bigBatch := base
	bigBatch.BatchSize = 4
	bigBatchEst := EstimateMemory(bigBatch, model7B4BitBytes, 4, 16.0)
	if bigBatchEst.Level != "warn" && bigBatchEst.Level != "danger" {
		t.Fatalf("expected large batch_size=4 to escalate to warn/danger, got %q (ratio=%.2f)", bigBatchEst.Level, bigBatchEst.UsageRatio)
	}
	if bigBatchEst.MaxGB <= baseEst.MaxGB {
		t.Errorf("expected bigBatch MaxGB (%.2f) > base MaxGB (%.2f)", bigBatchEst.MaxGB, baseEst.MaxGB)
	}
	if bigBatchEst.Advice == "" {
		t.Errorf("expected non-empty advice for %q", bigBatchEst.Level)
	}

	noGC := base
	noGC.GradCheckpoint = false
	noGCEst := EstimateMemory(noGC, model7B4BitBytes, 4, 16.0)
	if noGCEst.Level != "warn" && noGCEst.Level != "danger" {
		t.Fatalf("expected grad_checkpoint=false to escalate to warn/danger, got %q (ratio=%.2f)", noGCEst.Level, noGCEst.UsageRatio)
	}
	if noGCEst.MaxGB <= baseEst.MaxGB {
		t.Errorf("expected noGC MaxGB (%.2f) > base MaxGB (%.2f)", noGCEst.MaxGB, baseEst.MaxGB)
	}
}

func TestBuildYAMLAndResumeAndQLoRAMapping(t *testing.T) {
	cfg := RunConfig{
		Mode:           "qlora",
		Iters:          300,
		BatchSize:      1,
		LearningRate:   1e-5,
		MaxSeqLength:   2048,
		NumLayers:      16,
		LoRARank:       8,
		LoRAScale:      16.0,
		LoRADropout:    0.05,
		GradCheckpoint: true,
		MaskPrompt:     true,
		StepsPerReport: 10,
		StepsPerEval:   50,
		SaveEvery:      50,
		ValBatches:     25,
		Seed:           42,
	}

	raw, err := BuildYAML("/models/qwen 7b", "/data/my dataset", "/runs/r1/adapters", cfg)
	if err != nil {
		t.Fatalf("BuildYAML failed: %v", err)
	}

	var parsed map[string]any
	if err := yaml.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("yaml.Unmarshal failed: %v\nraw:\n%s", err, string(raw))
	}

	if parsed["model"] != "/models/qwen 7b" {
		t.Errorf("model=%v", parsed["model"])
	}
	if parsed["data"] != "/data/my dataset" {
		t.Errorf("data=%v", parsed["data"])
	}
	if parsed["adapter_path"] != "/runs/r1/adapters" {
		t.Errorf("adapter_path=%v", parsed["adapter_path"])
	}
	if parsed["train"] != true {
		t.Errorf("train=%v, want true", parsed["train"])
	}
	if parsed["fine_tune_type"] != "lora" {
		t.Errorf("qlora must map to fine_tune_type=lora, got %v", parsed["fine_tune_type"])
	}
	if _, hasResume := parsed["resume_adapter_file"]; hasResume {
		t.Errorf("did not expect resume_adapter_file when ParentCheckpoint is empty")
	}

	requiredKeys := []string{
		"iters", "batch_size", "learning_rate", "max_seq_length", "num_layers",
		"lora_parameters", "grad_checkpoint", "mask_prompt", "steps_per_report",
		"steps_per_eval", "save_every", "val_batches", "seed",
	}
	for _, k := range requiredKeys {
		if _, ok := parsed[k]; !ok {
			t.Errorf("missing required YAML key %q", k)
		}
	}
	loraParams, ok := parsed["lora_parameters"].(map[string]any)
	if !ok {
		t.Fatalf("lora_parameters is not a map: %T", parsed["lora_parameters"])
	}
	scaleVal, ok := asFloat(loraParams["scale"])
	if !ok || scaleVal != 16.0 || loraParams["rank"] != 8 || loraParams["dropout"] != 0.05 {
		t.Errorf("unexpected lora_parameters: %#v", loraParams)
	}

	// dora 模式与续训字段
	cfg.Mode = "dora"
	cfg.ParentCheckpoint = "/runs/parent/adapters/0000100_adapters.safetensors"
	rawResume, err := BuildYAML("/models/qwen 7b", "/data/my dataset", "/runs/r2/adapters", cfg)
	if err != nil {
		t.Fatalf("BuildYAML resume failed: %v", err)
	}
	var parsedResume map[string]any
	if err := yaml.Unmarshal(rawResume, &parsedResume); err != nil {
		t.Fatalf("yaml.Unmarshal resume failed: %v", err)
	}
	if parsedResume["fine_tune_type"] != "dora" {
		t.Errorf("fine_tune_type=%v, want dora", parsedResume["fine_tune_type"])
	}
	if parsedResume["resume_adapter_file"] != cfg.ParentCheckpoint {
		t.Errorf("resume_adapter_file=%v, want %q", parsedResume["resume_adapter_file"], cfg.ParentCheckpoint)
	}
}

func TestBuildYAMLFloatFormattingYAML11(t *testing.T) {
	cfg := RunConfig{
		Mode:           "lora",
		Iters:          100,
		BatchSize:      1,
		LearningRate:   1e-5,
		MaxSeqLength:   1024,
		NumLayers:      16,
		LoRARank:       8,
		LoRAScale:      16.0,
		LoRADropout:    0.05,
		StepsPerReport: 10,
		StepsPerEval:   50,
		SaveEvery:      50,
		ValBatches:     10,
	}
	raw, err := BuildYAML("/m", "/d", "/a", cfg)
	if err != nil {
		t.Fatalf("BuildYAML failed: %v", err)
	}
	text := string(raw)
	if !strings.Contains(text, "learning_rate: 0.00001") {
		t.Errorf("expected explicit decimal float for learning_rate (1e-5), got YAML:\n%s", text)
	}
	if !strings.Contains(text, "scale: 16.0") {
		t.Errorf("expected explicit decimal float for scale (16.0), got YAML:\n%s", text)
	}

	// 极小科学计数法浮点数也必须包含小数点，兼容 YAML 1.1。
	cfg.LearningRate = 1e-12
	rawTiny, err := BuildYAML("/m", "/d", "/a", cfg)
	if err != nil {
		t.Fatalf("BuildYAML tiny lr failed: %v", err)
	}
	if !strings.Contains(string(rawTiny), "learning_rate: 1.0e-12") {
		t.Errorf("expected decimal point in scientific notation float, got YAML:\n%s", string(rawTiny))
	}
}

func TestBuildYAMLRejectsInvalidHyperparams(t *testing.T) {
	valid := RunConfig{
		Mode:           "lora",
		Iters:          100,
		BatchSize:      1,
		LearningRate:   1e-5,
		MaxSeqLength:   1024,
		NumLayers:      16,
		LoRARank:       8,
		LoRAScale:      16.0,
		LoRADropout:    0.05,
		StepsPerReport: 10,
		StepsPerEval:   50,
		SaveEvery:      50,
		ValBatches:     10,
	}

	cases := []struct {
		name   string
		mutate func(*RunConfig)
	}{
		{"steps_per_report=0", func(c *RunConfig) { c.StepsPerReport = 0 }},
		{"steps_per_eval=0", func(c *RunConfig) { c.StepsPerEval = 0 }},
		{"save_every=0", func(c *RunConfig) { c.SaveEvery = 0 }},
		{"num_layers=0", func(c *RunConfig) { c.NumLayers = 0 }},
		{"num_layers=-2", func(c *RunConfig) { c.NumLayers = -2 }},
		{"lora_scale=0", func(c *RunConfig) { c.LoRAScale = 0 }},
		{"lora_dropout=-0.1", func(c *RunConfig) { c.LoRADropout = -0.1 }},
		{"lora_dropout=1.0", func(c *RunConfig) { c.LoRADropout = 1.0 }},
		{"val_batches=0", func(c *RunConfig) { c.ValBatches = 0 }},
		{"val_batches=-2", func(c *RunConfig) { c.ValBatches = -2 }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := valid
			tc.mutate(&cfg)
			if _, err := BuildYAML("/m", "/d", "/a", cfg); err == nil {
				t.Fatalf("expected BuildYAML to reject %s", tc.name)
			}
		})
	}

	// 合法边界值：num_layers=-1、val_batches=-1、lora_dropout=0 必须放行。
	okCfg := valid
	okCfg.NumLayers = -1
	okCfg.ValBatches = -1
	okCfg.LoRADropout = 0
	if _, err := BuildYAML("/m", "/d", "/a", okCfg); err != nil {
		t.Fatalf("expected valid boundary config to pass, got: %v", err)
	}
}

func asFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}
