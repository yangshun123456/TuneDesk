package model

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestIsNativeGGUFModelType(t *testing.T) {
	cases := []struct {
		modelType string
		want      bool
	}{
		{"llama", true},
		{"Llama", true},
		{"  MISTRAL  ", true},
		{"mixtral", true},
		{"qwen2", false},
		{"qwen3", false},
		{"gemma2", false},
		{"phi3", false},
		{"", false},
	}
	for _, tc := range cases {
		if got := IsNativeGGUFModelType(tc.modelType); got != tc.want {
			t.Errorf("IsNativeGGUFModelType(%q) = %v, want %v", tc.modelType, got, tc.want)
		}
	}
}

func TestScanHFCacheDirs_SymlinksIncompleteAndMetadata(t *testing.T) {
	cacheDir := t.TempDir()

	// 1) 标准 HF 缓存布局：quantization.bits=4 的 qwen2 模型，含真实 blobs + snapshots/<hash> 符号链接
	qwenRepoDir := filepath.Join(cacheDir, "models--mlx-community--Qwen2.5-1.5B-Instruct-4bit")
	qwenBlobsDir := filepath.Join(qwenRepoDir, "blobs")
	qwenSnapDir := filepath.Join(qwenRepoDir, "snapshots", "rev-qwen-1")
	mustMkdirAll(t, qwenBlobsDir)
	mustMkdirAll(t, qwenSnapDir)
	mustMkdirAll(t, filepath.Join(qwenRepoDir, "refs"))

	qwenCfgContent := []byte(`{"model_type":"qwen2","quantization":{"bits":4,"group_size":64}}`)
	qwenWeightsContent := make([]byte, 4096)
	for i := range qwenWeightsContent {
		qwenWeightsContent[i] = byte(i % 251)
	}
	qwenCfgBlob := filepath.Join(qwenBlobsDir, "sha-qwen-cfg")
	qwenWtBlob := filepath.Join(qwenBlobsDir, "sha-qwen-wt")
	mustWriteFile(t, qwenCfgBlob, qwenCfgContent)
	mustWriteFile(t, qwenWtBlob, qwenWeightsContent)
	mustWriteFile(t, filepath.Join(qwenRepoDir, "refs", "main"), []byte("rev-qwen-1\n"))

	mustSymlink(t, "../../blobs/sha-qwen-cfg", filepath.Join(qwenSnapDir, "config.json"))
	mustSymlink(t, "../../blobs/sha-qwen-wt", filepath.Join(qwenSnapDir, "model.safetensors"))
	// 重复指向同一个 blob 的符号链接不应重复计入 SizeBytes
	mustSymlink(t, "../../blobs/sha-qwen-wt", filepath.Join(qwenSnapDir, "model-alias.safetensors"))
	// 额外混入一个悬空符号链接，扫描器应安全忽略且不崩溃
	mustSymlink(t, "../../blobs/does-not-exist", filepath.Join(qwenSnapDir, "extra-broken.bin"))

	// 2) 未量化 llama 模型：应识别 NativeGGUF=true 且 QuantBits=0
	llamaRepoDir := filepath.Join(cacheDir, "models--meta-llama--Llama-3.2-1B-Instruct")
	llamaSnapDir := filepath.Join(llamaRepoDir, "snapshots", "rev-llama-1")
	mustMkdirAll(t, llamaSnapDir)
	llamaCfgContent := []byte(`{"model_type":"llama"}`)
	llamaWtContent := make([]byte, 2048)
	mustWriteFile(t, filepath.Join(llamaSnapDir, "config.json"), llamaCfgContent)
	mustWriteFile(t, filepath.Join(llamaSnapDir, "model-00001-of-00001.safetensors"), llamaWtContent)

	// 3) 残缺目录 A：仅有悬空符号链接
	danglingSnapDir := filepath.Join(cacheDir, "models--org--dangling-only", "snapshots", "rev-1")
	mustMkdirAll(t, danglingSnapDir)
	mustSymlink(t, "../../blobs/missing-cfg", filepath.Join(danglingSnapDir, "config.json"))
	mustSymlink(t, "../../blobs/missing-wt", filepath.Join(danglingSnapDir, "model.safetensors"))

	// 4) 残缺目录 B：缺少 config.json
	noCfgSnapDir := filepath.Join(cacheDir, "models--org--no-config", "snapshots", "rev-1")
	mustMkdirAll(t, noCfgSnapDir)
	mustWriteFile(t, filepath.Join(noCfgSnapDir, "model.safetensors"), make([]byte, 1024))

	// 5) 残缺目录 C：缺少 *.safetensors
	noWtSnapDir := filepath.Join(cacheDir, "models--org--no-weights", "snapshots", "rev-1")
	mustMkdirAll(t, noWtSnapDir)
	mustWriteFile(t, filepath.Join(noWtSnapDir, "config.json"), []byte(`{"model_type":"qwen2"}`))

	// 6) 残缺目录 D：空 safetensors 文件
	emptyWtSnapDir := filepath.Join(cacheDir, "models--org--empty-weights", "snapshots", "rev-1")
	mustMkdirAll(t, emptyWtSnapDir)
	mustWriteFile(t, filepath.Join(emptyWtSnapDir, "config.json"), []byte(`{"model_type":"qwen2"}`))
	mustWriteFile(t, filepath.Join(emptyWtSnapDir, "model.safetensors"), nil)

	// 7) 残缺目录 E：无效 config.json（非 JSON 对象）
	badCfgSnapDir := filepath.Join(cacheDir, "models--org--bad-config", "snapshots", "rev-1")
	mustMkdirAll(t, badCfgSnapDir)
	mustWriteFile(t, filepath.Join(badCfgSnapDir, "config.json"), []byte(`["not-an-object"]`))
	mustWriteFile(t, filepath.Join(badCfgSnapDir, "model.safetensors"), make([]byte, 512))

	records := ScanHFCacheDirs([]string{cacheDir, filepath.Join(cacheDir, "non-existent")})
	if len(records) != 2 {
		t.Fatalf("expected 2 valid models, got %d: %+v", len(records), records)
	}

	byRepo := make(map[string]ModelRecord, len(records))
	for _, rec := range records {
		byRepo[rec.RepoID] = rec
	}

	qwen, ok := byRepo["mlx-community/Qwen2.5-1.5B-Instruct-4bit"]
	if !ok {
		t.Fatalf("missing qwen record in %+v", records)
	}
	wantQwenSize := int64(len(qwenCfgContent) + len(qwenWeightsContent))
	if qwen.SizeBytes != wantQwenSize {
		t.Fatalf("qwen SizeBytes = %d, want %d (must dereference symlinks and dedup blobs)", qwen.SizeBytes, wantQwenSize)
	}
	if qwen.ModelType != "qwen2" {
		t.Fatalf("qwen ModelType = %q, want %q", qwen.ModelType, "qwen2")
	}
	if qwen.QuantBits != 4 {
		t.Fatalf("qwen QuantBits = %d, want 4", qwen.QuantBits)
	}
	if qwen.NativeGGUF {
		t.Fatalf("qwen NativeGGUF = true, want false")
	}
	if qwen.Source != SourceHFCache {
		t.Fatalf("qwen Source = %q, want %q", qwen.Source, SourceHFCache)
	}
	if qwen.LocalPath != qwenSnapDir {
		t.Fatalf("qwen LocalPath = %q, want %q", qwen.LocalPath, qwenSnapDir)
	}

	llama, ok := byRepo["meta-llama/Llama-3.2-1B-Instruct"]
	if !ok {
		t.Fatalf("missing llama record in %+v", records)
	}
	wantLlamaSize := int64(len(llamaCfgContent) + len(llamaWtContent))
	if llama.SizeBytes != wantLlamaSize {
		t.Fatalf("llama SizeBytes = %d, want %d", llama.SizeBytes, wantLlamaSize)
	}
	if llama.ModelType != "llama" {
		t.Fatalf("llama ModelType = %q, want %q", llama.ModelType, "llama")
	}
	if llama.QuantBits != 0 {
		t.Fatalf("llama QuantBits = %d, want 0", llama.QuantBits)
	}
	if !llama.NativeGGUF {
		t.Fatalf("llama NativeGGUF = false, want true")
	}
}

func TestScanHFCacheDirs_MultiRootDeduplication(t *testing.T) {
	rootReal := t.TempDir()
	snapDir := filepath.Join(rootReal, "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit", "snapshots", "rev-1")
	mustMkdirAll(t, snapDir)
	mustWriteFile(t, filepath.Join(snapDir, "config.json"), []byte(`{"model_type":"qwen2","quantization":{"bits":4}}`))
	mustWriteFile(t, filepath.Join(snapDir, "model.safetensors"), make([]byte, 1024))

	// 第二个缓存根目录通过符号链接指向同一个物理目录
	aliasParent := t.TempDir()
	rootAlias := filepath.Join(aliasParent, "cache-alias")
	mustSymlink(t, rootReal, rootAlias)

	records := ScanHFCacheDirs([]string{rootReal, rootAlias, rootReal})
	if len(records) != 1 {
		t.Fatalf("expected 1 deduplicated record across overlapping/symlinked cache roots, got %d: %+v", len(records), records)
	}
	if records[0].RepoID != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" {
		t.Fatalf("unexpected RepoID: %+v", records[0])
	}
}

func TestScanHFCacheDirsWithDetails_ReportsSkipReasons(t *testing.T) {
	cacheDir := t.TempDir()

	// 1) 有效模型不应出现在 skipped
	validSnap := filepath.Join(cacheDir, "models--org--valid", "snapshots", "rev-1")
	mustMkdirAll(t, validSnap)
	mustWriteFile(t, filepath.Join(validSnap, "config.json"), []byte(`{"model_type":"qwen2"}`))
	mustWriteFile(t, filepath.Join(validSnap, "model.safetensors"), make([]byte, 256))

	// 2) GGUF 仓库（无 config.json / safetensors）
	ggufSnap := filepath.Join(cacheDir, "models--bartowski--Demo-GGUF", "snapshots", "rev-1")
	mustMkdirAll(t, ggufSnap)
	mustWriteFile(t, filepath.Join(ggufSnap, "Demo-Q4_K_M.gguf"), make([]byte, 512))

	// 3) 仅含 pytorch_model.bin 的仓库
	binSnap := filepath.Join(cacheDir, "models--org--legacy-bin", "snapshots", "rev-1")
	mustMkdirAll(t, binSnap)
	mustWriteFile(t, filepath.Join(binSnap, "config.json"), []byte(`{"model_type":"llama"}`))
	mustWriteFile(t, filepath.Join(binSnap, "pytorch_model.bin"), make([]byte, 512))

	// 4) 含有未完成 .incomplete 分片且无 safetensors
	incRepo := filepath.Join(cacheDir, "models--org--incomplete-dl")
	incBlobs := filepath.Join(incRepo, "blobs")
	incSnap := filepath.Join(incRepo, "snapshots", "rev-1")
	mustMkdirAll(t, incBlobs)
	mustMkdirAll(t, incSnap)
	mustWriteFile(t, filepath.Join(incBlobs, "sha-1.incomplete"), make([]byte, 128))
	mustWriteFile(t, filepath.Join(incSnap, "config.json"), []byte(`{"model_type":"qwen2"}`))

	// 5) 缺少 snapshots 目录
	mustMkdirAll(t, filepath.Join(cacheDir, "models--org--no-snaps"))

	// 6) 悬空符号链接
	danglingSnap := filepath.Join(cacheDir, "models--org--dangling", "snapshots", "rev-1")
	mustMkdirAll(t, danglingSnap)
	mustSymlink(t, "../../blobs/missing-cfg", filepath.Join(danglingSnap, "config.json"))
	mustSymlink(t, "../../blobs/missing-wt", filepath.Join(danglingSnap, "model.safetensors"))

	res := ScanHFCacheDirsWithDetails([]string{cacheDir})
	if len(res.Models) != 1 || res.Models[0].RepoID != "org/valid" {
		t.Fatalf("expected 1 valid model org/valid, got %+v", res.Models)
	}
	if len(res.Skipped) != 5 {
		t.Fatalf("expected 5 skipped entries, got %d: %+v", len(res.Skipped), res.Skipped)
	}

	skipByRepo := make(map[string]ScanSkippedItem, len(res.Skipped))
	for _, sk := range res.Skipped {
		skipByRepo[sk.RepoID] = sk
	}

	checks := []struct {
		repoID string
		wants  []string
	}{
		{"bartowski/Demo-GGUF", []string{"GGUF", "config.json"}},
		{"org/legacy-bin", []string{".safetensors", "pytorch_model.bin"}},
		{"org/incomplete-dl", []string{".safetensors", ".incomplete"}},
		{"org/no-snaps", []string{"snapshots"}},
		{"org/dangling", []string{"符号链接"}},
	}
	for _, c := range checks {
		item, ok := skipByRepo[c.repoID]
		if !ok {
			t.Errorf("missing skipped item for %q in %+v", c.repoID, res.Skipped)
			continue
		}
		for _, want := range c.wants {
			if !strings.Contains(item.Reason, want) {
				t.Errorf("skipped reason for %q = %q, want substring %q", c.repoID, item.Reason, want)
			}
		}
	}
}

func mustMkdirAll(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", dir, err)
	}
}

func mustWriteFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func mustSymlink(t *testing.T, oldname, newname string) {
	t.Helper()
	if err := os.Symlink(oldname, newname); err != nil {
		t.Fatalf("symlink %s -> %s: %v", newname, oldname, err)
	}
}

func TestInspectModelCapability(t *testing.T) {
	tmp := t.TempDir()
	cases := []struct {
		name         string
		cfg          string
		wantCap      string
		wantTTSType  string
		wantSpeakers []string
		wantVLM      bool
	}{
		{
			name:    "qwen3_asr",
			cfg:     `{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}`,
			wantCap: CapabilityASR,
		},
		{
			name:         "qwen3_tts_custom_voice",
			cfg:          `{"model_type":"qwen3_tts","tts_model_type":"custom_voice","talker_config":{"spk_id":{"vivian":1,"serena":2,"":3,"bad":"ignored"}}}`,
			wantCap:      CapabilityTTS,
			wantTTSType:  "custom_voice",
			wantSpeakers: []string{"serena", "vivian"},
		},
		{
			name:        "qwen3_tts_voice_design",
			cfg:         `{"model_type":"qwen3_tts","tts_model_type":"voice_design"}`,
			wantCap:     CapabilityTTS,
			wantTTSType: "voice_design",
		},
		{
			name:        "qwen3_tts_base",
			cfg:         `{"model_type":"qwen3_tts","tts_model_type":"base"}`,
			wantCap:     CapabilityTTS,
			wantTTSType: "base",
		},
		{
			name:    "qwen2_5_vl",
			cfg:     `{"model_type":"qwen2_5_vl","architectures":["Qwen2_5_VLForConditionalGeneration"]}`,
			wantCap: CapabilityVLM,
			wantVLM: true,
		},
		{
			name:    "qwen2_text",
			cfg:     `{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"]}`,
			wantCap: CapabilityLLM,
		},
		{
			name:    "corrupt_json",
			cfg:     `{bad`,
			wantCap: CapabilityLLM,
		},
		{
			name:    "array_json",
			cfg:     `["not","object"]`,
			wantCap: CapabilityLLM,
		},
		{
			name:        "tts_with_array_spk_id",
			cfg:         `{"model_type":"qwen3_tts","tts_model_type":"base","talker_config":{"spk_id":["unexpected"]}}`,
			wantCap:     CapabilityTTS,
			wantTTSType: "base",
		},
		{
			name:    "asr_with_non_string_arch",
			cfg:     `{"model_type":"qwen3_asr","architectures":[123,"Qwen3ASRForConditionalGeneration"]}`,
			wantCap: CapabilityASR,
		},
	}

	for _, tc := range cases {
		dir := filepath.Join(tmp, tc.name)
		mustMkdirAll(t, dir)
		mustWriteFile(t, filepath.Join(dir, "config.json"), []byte(tc.cfg))

		got := InspectModelCapability(dir)
		if got.Capability != tc.wantCap {
			t.Errorf("%s: Capability = %q, want %q", tc.name, got.Capability, tc.wantCap)
		}
		if got.TTSModelType != tc.wantTTSType {
			t.Errorf("%s: TTSModelType = %q, want %q", tc.name, got.TTSModelType, tc.wantTTSType)
		}
		if !reflect.DeepEqual(got.TTSSpeakers, tc.wantSpeakers) {
			t.Errorf("%s: TTSSpeakers = %#v, want %#v", tc.name, got.TTSSpeakers, tc.wantSpeakers)
		}
		if gotVLM := IsVLMConfig(dir); gotVLM != tc.wantVLM {
			t.Errorf("%s: IsVLMConfig = %v, want %v", tc.name, gotVLM, tc.wantVLM)
		}
	}
}

func TestInspectModelDirQwenAudioWithoutRootTokenizer(t *testing.T) {
	tmp := t.TempDir()

	ttsDir := filepath.Join(tmp, "tts")
	mustMkdirAll(t, ttsDir)
	mustWriteFile(t, filepath.Join(ttsDir, "config.json"), []byte(`{"model_type":"qwen3_tts","tts_model_type":"base"}`))
	mustWriteFile(t, filepath.Join(ttsDir, "model.safetensors"), make([]byte, 128))
	if _, err := inspectModelDir(ttsDir, true); err != nil {
		t.Fatalf("expected qwen3_tts manual import without root tokenizer to pass, got %v", err)
	}

	asrDir := filepath.Join(tmp, "asr")
	mustMkdirAll(t, asrDir)
	mustWriteFile(t, filepath.Join(asrDir, "config.json"), []byte(`{"model_type":"qwen3_asr"}`))
	mustWriteFile(t, filepath.Join(asrDir, "model.safetensors"), make([]byte, 128))
	if _, err := inspectModelDir(asrDir, true); err != nil {
		t.Fatalf("expected qwen3_asr manual import without root tokenizer to pass, got %v", err)
	}

	llmDir := filepath.Join(tmp, "llm")
	mustMkdirAll(t, llmDir)
	mustWriteFile(t, filepath.Join(llmDir, "config.json"), []byte(`{"model_type":"qwen2"}`))
	mustWriteFile(t, filepath.Join(llmDir, "model.safetensors"), make([]byte, 128))
	if _, err := inspectModelDir(llmDir, true); err == nil {
		t.Fatalf("expected qwen2 manual import without root tokenizer to fail")
	}
}

func TestInspectModelDirRejectsSubdirOnlySafetensors(t *testing.T) {
	tmp := t.TempDir()

	incompleteTTS := filepath.Join(tmp, "qwen3-tts-incomplete")
	mustMkdirAll(t, filepath.Join(incompleteTTS, "speech_tokenizer"))
	mustWriteFile(t, filepath.Join(incompleteTTS, "config.json"), []byte(`{"model_type":"qwen3_tts","tts_model_type":"base"}`))
	mustWriteFile(t, filepath.Join(incompleteTTS, "speech_tokenizer", "model.safetensors"), make([]byte, 128))

	if _, err := inspectModelDir(incompleteTTS, false); err == nil {
		t.Fatal("expected incomplete qwen3_tts snapshot with only speech_tokenizer/model.safetensors to fail")
	}
}
