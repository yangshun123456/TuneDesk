package adapter

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/model"
	"mlx-workbench/internal/task"
)

type testEnv struct {
	paths    config.Paths
	settings *config.Store
	database *db.DB
	tasks    *task.Manager
	envSvc   *env.Service
	modelSvc *model.Service
	svc      *Service
	baseDir  string
	baseID   string
}

func setupTestEnv(t *testing.T) *testEnv {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs failed: %v", err)
	}
	settings := config.NewStore(paths)
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open failed: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })

	// 创建假的 MLX python 可执行文件
	mlxBin := filepath.Join(paths.MLXVenvDir, "bin")
	if err := os.MkdirAll(mlxBin, 0o755); err != nil {
		t.Fatalf("mkdir mlx bin failed: %v", err)
	}
	pyPath := filepath.Join(mlxBin, "python")
	if err := os.WriteFile(pyPath, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write fake python failed: %v", err)
	}

	tasks := task.NewManager(nil)
	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	envSvc := env.NewService(paths, settings, tokens, tasks)
	modelSvc := model.NewService(paths, settings, tokens, database, tasks, envSvc)
	svc := NewService(paths, settings, database, tasks, envSvc, modelSvc)

	// 准备一个底座模型目录并写入 models 表
	baseDir := filepath.Join(t.TempDir(), "base-qwen2")
	if err := os.MkdirAll(baseDir, 0o755); err != nil {
		t.Fatalf("mkdir base model failed: %v", err)
	}
	writeFile(t, filepath.Join(baseDir, "config.json"), `{"model_type":"qwen2","quantization":{"bits":4}}`)
	writeFile(t, filepath.Join(baseDir, "tokenizer.json"), `{}`)
	writeFile(t, filepath.Join(baseDir, "model.safetensors"), "base-weights")

	baseID := "base-model-1"
	if _, err := database.SQL().Exec(
		`INSERT INTO models (id, repo_id, local_path, model_type, quant_bits, size_bytes, source, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		baseID, "mlx-community/Qwen2.5-0.5B-Instruct-4bit", baseDir, "qwen2", 4, 128, model.SourceHFCache, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert base model failed: %v", err)
	}

	return &testEnv{
		paths:    paths,
		settings: settings,
		database: database,
		tasks:    tasks,
		envSvc:   envSvc,
		modelSvc: modelSvc,
		svc:      svc,
		baseDir:  baseDir,
		baseID:   baseID,
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s failed: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s failed: %v", path, err)
	}
}

func makeAdapterDir(t *testing.T, parent, name string, files map[string]string) string {
	t.Helper()
	dir := filepath.Join(parent, name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir adapter dir failed: %v", err)
	}
	for fname, content := range files {
		writeFile(t, filepath.Join(dir, fname), content)
	}
	return dir
}

func waitHeavyIdle(t *testing.T, tasks *task.Manager) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if tasks.Active() == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("heavy task did not release lock in time: %+v", tasks.Active())
}

func TestList_CheckpointsSortedAndIdentifiesFinal(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "lora-sorted", map[string]string{
		"adapter_config.json":         `{"lora_layers": 16}`,
		"0000300_adapters.safetensors": "weights-300",
		"0000100_adapters.safetensors": "weights-100-long",
		"0000200_adapters.safetensors": "w200",
		"adapters.safetensors":        "final-weights",
	})

	if _, err := te.svc.ImportExternal("排序测试", te.baseID, adapterDir, "初始备注"); err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	list, err := te.svc.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if len(list) != 1 {
		t.Fatalf("expected 1 adapter, got %d", len(list))
	}
	rec := list[0]
	if rec.BaseModelName != "mlx-community/Qwen2.5-0.5B-Instruct-4bit" {
		t.Fatalf("unexpected BaseModelName: %q", rec.BaseModelName)
	}
	if rec.BestCheckpoint != "adapters.safetensors" {
		t.Fatalf("expected BestCheckpoint=adapters.safetensors, got %q", rec.BestCheckpoint)
	}
	if len(rec.Checkpoints) != 4 {
		t.Fatalf("expected 4 checkpoints, got %d: %+v", len(rec.Checkpoints), rec.Checkpoints)
	}

	wantOrder := []struct {
		name    string
		step    int
		isFinal bool
		size    int64
	}{
		{"0000100_adapters.safetensors", 100, false, int64(len("weights-100-long"))},
		{"0000200_adapters.safetensors", 200, false, int64(len("w200"))},
		{"0000300_adapters.safetensors", 300, false, int64(len("weights-300"))},
		{"adapters.safetensors", 0, true, int64(len("final-weights"))},
	}
	for i, w := range wantOrder {
		got := rec.Checkpoints[i]
		if got.Filename != w.name || got.Step != w.step || got.IsFinal != w.isFinal || got.SizeBytes != w.size {
			t.Fatalf("checkpoint[%d] mismatch: got=%+v want=%+v", i, got, w)
		}
		if got.FullPath != filepath.Join(adapterDir, w.name) {
			t.Fatalf("checkpoint[%d] FullPath mismatch: got=%q", i, got.FullPath)
		}
	}
}

func TestImportExternal_ValidationErrors(t *testing.T) {
	te := setupTestEnv(t)

	// 缺少 adapter_config.json 必须返回中文错误
	noConfigDir := makeAdapterDir(t, t.TempDir(), "no-config", map[string]string{
		"adapters.safetensors": "weights",
	})
	_, err := te.svc.ImportExternal("缺配置", te.baseID, noConfigDir, "")
	if err == nil {
		t.Fatal("expected error when adapter_config.json is missing")
	}
	if !strings.Contains(err.Error(), "adapter_config.json") || !strings.Contains(err.Error(), "缺少") {
		t.Fatalf("expected Chinese error mentioning missing adapter_config.json, got: %v", err)
	}

	// 缺少权重文件
	noWeightDir := makeAdapterDir(t, t.TempDir(), "no-weight", map[string]string{
		"adapter_config.json": `{"lora_layers": 8}`,
	})
	_, err = te.svc.ImportExternal("缺权重", te.baseID, noWeightDir, "")
	if err == nil || !strings.Contains(err.Error(), "权重") {
		t.Fatalf("expected Chinese error mentioning missing weights, got: %v", err)
	}

	// 只有步数检查点时可正常导入且选最大 step 为 best_checkpoint
	stepOnlyDir := makeAdapterDir(t, t.TempDir(), "step-only", map[string]string{
		"adapter_config.json":          `{"lora_layers": 8}`,
		"0000100_adapters.safetensors": "w100",
		"0000200_adapters.safetensors": "w200",
	})
	rec, err := te.svc.ImportExternal("仅步数", te.baseID, stepOnlyDir, "note")
	if err != nil {
		t.Fatalf("expected valid step-only import, got: %v", err)
	}
	if rec.BestCheckpoint != "0000200_adapters.safetensors" {
		t.Fatalf("expected best checkpoint 0000200_adapters.safetensors, got %q", rec.BestCheckpoint)
	}

	// 重复导入同一目录应返回中文错误
	if _, err := te.svc.ImportExternal("重复导入", te.baseID, stepOnlyDir, ""); err == nil {
		t.Fatal("expected error on duplicate adapter import")
	}
}

func TestUpdateMeta(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "meta-dir", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	rec, err := te.svc.ImportExternal("旧名称", te.baseID, adapterDir, "旧备注")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	if err := te.svc.UpdateMeta(rec.ID, "新名称", "新备注内容"); err != nil {
		t.Fatalf("UpdateMeta failed: %v", err)
	}
	list, err := te.svc.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if list[0].Name != "新名称" || list[0].Notes != "新备注内容" {
		t.Fatalf("unexpected updated meta: %+v", list[0])
	}

	if err := te.svc.UpdateMeta(rec.ID, "   ", "notes"); err == nil {
		t.Fatal("expected error for empty name")
	}
	if err := te.svc.UpdateMeta("non-existent", "名称", "notes"); err == nil {
		t.Fatal("expected error for non-existent adapter id")
	}
}

func TestDeleteCheckpoint_IsolationTraversalAndBestUpdate(t *testing.T) {
	te := setupTestEnv(t)
	parent := t.TempDir()
	outsideSecret := filepath.Join(parent, "secret.txt")
	writeFile(t, outsideSecret, "do-not-delete")

	adapterDir := makeAdapterDir(t, parent, "ckpt-del", map[string]string{
		"adapter_config.json":          `{"lora_layers": 8}`,
		"0000100_adapters.safetensors": "w100",
		"0000200_adapters.safetensors": "w200",
		"adapters.safetensors":         "final",
	})
	rec, err := te.svc.ImportExternal("删检查点测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	// 拒绝路径穿越与非检查点文件
	for _, bad := range []string{"../secret.txt", "sub/0000100_adapters.safetensors", "adapter_config.json", "/etc/passwd", ".."} {
		if err := te.svc.DeleteCheckpoint(rec.ID, bad); err == nil {
			t.Fatalf("expected error deleting invalid filename %q", bad)
		}
	}
	if _, err := os.Stat(outsideSecret); err != nil {
		t.Fatalf("outside secret must remain intact: %v", err)
	}

	// 删除指定中间检查点不影响其它检查点
	if err := te.svc.DeleteCheckpoint(rec.ID, "0000200_adapters.safetensors"); err != nil {
		t.Fatalf("DeleteCheckpoint failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(adapterDir, "0000200_adapters.safetensors")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected 0000200_adapters.safetensors deleted, stat err=%v", err)
	}
	for _, keep := range []string{"0000100_adapters.safetensors", "adapters.safetensors", "adapter_config.json"} {
		if _, err := os.Stat(filepath.Join(adapterDir, keep)); err != nil {
			t.Fatalf("expected %s to remain intact: %v", keep, err)
		}
	}

	// 删除当前 best_checkpoint（adapters.safetensors）后应自动更新为 0000100_adapters.safetensors
	if err := te.svc.DeleteCheckpoint(rec.ID, "adapters.safetensors"); err != nil {
		t.Fatalf("DeleteCheckpoint final failed: %v", err)
	}
	list, err := te.svc.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if list[0].BestCheckpoint != "0000100_adapters.safetensors" {
		t.Fatalf("expected best checkpoint updated to 0000100_adapters.safetensors, got %q", list[0].BestCheckpoint)
	}
}

func TestDeleteAdapter(t *testing.T) {
	te := setupTestEnv(t)
	dirKeep := makeAdapterDir(t, t.TempDir(), "keep-files", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	recKeep, err := te.svc.ImportExternal("仅删记录", te.baseID, dirKeep, "")
	if err != nil {
		t.Fatalf("ImportExternal keep failed: %v", err)
	}
	if err := te.svc.DeleteAdapter(recKeep.ID, false); err != nil {
		t.Fatalf("DeleteAdapter(false) failed: %v", err)
	}
	if _, err := os.Stat(dirKeep); err != nil {
		t.Fatalf("expected dirKeep intact when deleteFiles=false: %v", err)
	}

	dirDel := makeAdapterDir(t, t.TempDir(), "del-files", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	recDel, err := te.svc.ImportExternal("连文件删除", te.baseID, dirDel, "")
	if err != nil {
		t.Fatalf("ImportExternal del failed: %v", err)
	}
	if err := te.svc.DeleteAdapter(recDel.ID, true); err != nil {
		t.Fatalf("DeleteAdapter(true) failed: %v", err)
	}
	if _, err := os.Stat(dirDel); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected dirDel removed when deleteFiles=true, err=%v", err)
	}
}

func TestStageCheckpointDir(t *testing.T) {
	adapterDir := makeAdapterDir(t, t.TempDir(), "stage-test", map[string]string{
		"adapter_config.json":          `{"lora_layers": 8}`,
		"0000200_adapters.safetensors": "w200",
		"adapters.safetensors":         "final",
	})

	// final 不创建临时目录
	staged, cleanup, err := StageCheckpointDir(adapterDir, "adapters.safetensors")
	if err != nil {
		t.Fatalf("StageCheckpointDir final failed: %v", err)
	}
	if staged != filepath.Clean(adapterDir) {
		t.Fatalf("expected original dir for final checkpoint, got %q", staged)
	}
	cleanup()

	// 非 final 创建仅含软链的临时目录
	staged, cleanup, err = StageCheckpointDir(adapterDir, "0000200_adapters.safetensors")
	if err != nil {
		t.Fatalf("StageCheckpointDir step failed: %v", err)
	}
	if staged == filepath.Clean(adapterDir) {
		t.Fatal("expected separate temp dir for non-final checkpoint")
	}
	linkTarget, err := os.Readlink(filepath.Join(staged, "adapters.safetensors"))
	if err != nil {
		t.Fatalf("expected adapters.safetensors symlink: %v", err)
	}
	if linkTarget != filepath.Join(adapterDir, "0000200_adapters.safetensors") {
		t.Fatalf("unexpected weights symlink target: %q", linkTarget)
	}
	cfgTarget, err := os.Readlink(filepath.Join(staged, "adapter_config.json"))
	if err != nil {
		t.Fatalf("expected adapter_config.json symlink: %v", err)
	}
	if cfgTarget != filepath.Join(adapterDir, "adapter_config.json") {
		t.Fatalf("unexpected config symlink target: %q", cfgTarget)
	}
	cleanup()
	if _, err := os.Stat(staged); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected temp staged dir removed after cleanup, err=%v", err)
	}

	// 拒绝路径穿越与 0 字节文件
	if _, _, err := StageCheckpointDir(adapterDir, "../x.safetensors"); err == nil {
		t.Fatal("expected traversal rejection")
	}
	writeFile(t, filepath.Join(adapterDir, "0000999_adapters.safetensors"), "")
	if _, _, err := StageCheckpointDir(adapterDir, "0000999_adapters.safetensors"); err == nil {
		t.Fatal("expected empty checkpoint rejection")
	}
}

func TestCompareBaseVsLoRA_SequentialOrderAndStaging(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "cmp-lora", map[string]string{
		"adapter_config.json":          `{"lora_layers": 16}`,
		"0000200_adapters.safetensors": "w200-step",
		"adapters.safetensors":         "final",
	})
	rec, err := te.svc.ImportExternal("对比测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	var (
		mu             sync.Mutex
		stages         []string
		calls          [][]string
		inFlight       int32
		maxInFlight    int32
		stagedUsed     string
		stagedLinkDest string
	)

	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		cur := atomic.AddInt32(&inFlight, 1)
		defer atomic.AddInt32(&inFlight, -1)
		mu.Lock()
		if cur > maxInFlight {
			maxInFlight = cur
		}
		calls = append(calls, append([]string(nil), spec.Args...))
		idx := len(calls)
		mu.Unlock()

		// 模拟进程耗时，确保并发调用会暴露出 maxInFlight > 1
		time.Sleep(25 * time.Millisecond)

		var adapterArg string
		for i, a := range spec.Args {
			if strings.HasPrefix(a, "--adapter=") {
				adapterArg = strings.TrimPrefix(a, "--adapter=")
				break
			}
			if a == "--adapter" && i+1 < len(spec.Args) {
				adapterArg = spec.Args[i+1]
				break
			}
		}
		if adapterArg != "" {
			dest, err := os.Readlink(filepath.Join(adapterArg, "adapters.safetensors"))
			if err != nil {
				t.Errorf("expected symlink inside staged adapter dir %q: %v", adapterArg, err)
			}
			mu.Lock()
			stagedUsed = adapterArg
			stagedLinkDest = dest
			mu.Unlock()
		}

		var payload map[string]any
		if idx == 1 {
			payload = map[string]any{
				"event":       "result",
				"text":        "基座回答",
				"reasoning":   "基座思考",
				"duration_ms": 120,
				"tok_per_sec": 18.5,
			}
		} else {
			payload = map[string]any{
				"event":       "result",
				"text":        "微调回答",
				"reasoning":   "微调思考",
				"duration_ms": 150,
				"tok_per_sec": 16.2,
			}
		}
		b, _ := json.Marshal(payload)
		onLine("stdout", string(b))
		return nil
	}

	res, err := te.svc.CompareBaseVsLoRA(context.Background(), CompareRequest{
		BaseModelID:  te.baseID,
		AdapterID:    rec.ID,
		Checkpoint:   "0000200_adapters.safetensors",
		SystemPrompt: "你是助手",
		Prompt:       "你好",
		Temperature:  0.3,
		MaxTokens:    256,
	}, func(stage string) {
		mu.Lock()
		stages = append(stages, stage)
		mu.Unlock()
	})
	if err != nil {
		t.Fatalf("CompareBaseVsLoRA failed: %v", err)
	}

	if maxInFlight != 1 {
		t.Fatalf("expected strict sequential execution (maxInFlight=1), got %d", maxInFlight)
	}
	if !reflect.DeepEqual(stages, []string{StageBase, StageAdapter}) {
		t.Fatalf("unexpected stage sequence: %v", stages)
	}
	if len(calls) != 2 {
		t.Fatalf("expected 2 sequential calls, got %d", len(calls))
	}
	for _, a := range calls[0] {
		if a == "--adapter" || strings.HasPrefix(a, "--adapter=") {
			t.Fatalf("base call must not include --adapter: %v", calls[0])
		}
	}
	if stagedLinkDest != filepath.Join(adapterDir, "0000200_adapters.safetensors") {
		t.Fatalf("unexpected staged symlink target: %q", stagedLinkDest)
	}
	if stagedUsed != "" {
		if _, err := os.Stat(stagedUsed); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected staged temp dir cleaned up, stat err=%v", err)
		}
	}
	if res.BaseText != "基座回答" || res.BaseReasoning != "基座思考" || res.BaseDurationMs != 120 || res.BaseTokPerSec != 18.5 {
		t.Fatalf("unexpected base compare result: %+v", res)
	}
	if res.AdapterText != "微调回答" || res.AdapterReasoning != "微调思考" || res.AdapterDurationMs != 150 || res.AdapterTokPerSec != 16.2 {
		t.Fatalf("unexpected adapter compare result: %+v", res)
	}
	if te.tasks.Active() != nil {
		t.Fatalf("expected heavy lock released after CompareBaseVsLoRA, got %+v", te.tasks.Active())
	}
}

func TestCompareBaseVsLoRA_HeavyLockConflict(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "cmp-lock", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	rec, err := te.svc.ImportExternal("锁冲突测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}
	heldID, err := te.tasks.AcquireHeavy(task.KindTrain, "占用中训练", nil)
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}
	defer te.tasks.ReleaseHeavy(heldID)

	_, err = te.svc.CompareBaseVsLoRA(context.Background(), CompareRequest{
		AdapterID: rec.ID,
		Prompt:    "hi",
	}, nil)
	var conflictErr *task.ConflictError
	if !errors.As(err, &conflictErr) {
		t.Fatalf("expected *task.ConflictError, got %v", err)
	}
}

func TestStartFuse_RegistersFusedModelAndUpdatesExportJob(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "fuse-lora", map[string]string{
		"adapter_config.json":          `{"lora_layers": 16}`,
		"0000200_adapters.safetensors": "w200-fuse",
		"adapters.safetensors":         "final",
	})
	rec, err := te.svc.ImportExternal("融合测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	outDir := filepath.Join(t.TempDir(), "fused-qwen2")
	var (
		mu             sync.Mutex
		capturedArgs   []string
		stagedUsed     string
		stagedLinkDest string
	)
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		mu.Lock()
		capturedArgs = append([]string(nil), spec.Args...)
		mu.Unlock()
		for i := 0; i < len(spec.Args)-1; i++ {
			if spec.Args[i] == "--adapter-path" {
				stagedUsed = spec.Args[i+1]
				dest, err := os.Readlink(filepath.Join(stagedUsed, "adapters.safetensors"))
				if err != nil {
					t.Errorf("expected symlink in staged fuse dir: %v", err)
				}
				stagedLinkDest = dest
			}
		}
		writeFile(t, filepath.Join(outDir, "config.json"), `{"model_type":"qwen2"}`)
		writeFile(t, filepath.Join(outDir, "tokenizer.json"), `{}`)
		writeFile(t, filepath.Join(outDir, "model.safetensors"), "fused-model-weights")
		onLine("stdout", "Saving fused model...")
		return nil
	}

	jobID, err := te.svc.StartFuse(context.Background(), FuseRequest{
		BaseModelID: te.baseID,
		AdapterID:   rec.ID,
		Checkpoint:  "0000200_adapters.safetensors",
		OutputDir:   outDir,
		OutputName:  "Qwen2.5-Fused",
		Dequantize:  true,
	})
	if err != nil {
		t.Fatalf("StartFuse failed: %v", err)
	}
	if jobID == "" {
		t.Fatal("expected non-empty jobID")
	}

	waitHeavyIdle(t, te.tasks)

	wantSubArgs := []string{"-m", "mlx_lm.fuse", "--model", te.baseDir, "--save-path", outDir, "--dequantize"}
	joined := strings.Join(capturedArgs, " ")
	for _, want := range wantSubArgs {
		if !strings.Contains(joined, want) {
			t.Fatalf("expected fuse args to contain %q, got %v", want, capturedArgs)
		}
	}
	if stagedLinkDest != filepath.Join(adapterDir, "0000200_adapters.safetensors") {
		t.Fatalf("unexpected staged fuse symlink target: %q", stagedLinkDest)
	}
	if _, err := os.Stat(stagedUsed); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected staged fuse dir cleaned up, stat err=%v", err)
	}

	var kind, status, outPath string
	if err := te.database.SQL().QueryRow(
		`SELECT kind, status, output_path FROM export_jobs WHERE id = ?`,
		jobID,
	).Scan(&kind, &status, &outPath); err != nil {
		t.Fatalf("query export_jobs failed: %v", err)
	}
	if kind != "fuse" || status != "completed" || outPath != outDir {
		t.Fatalf("unexpected export_jobs row: kind=%q status=%q outPath=%q", kind, status, outPath)
	}

	var repoID, modelType, source string
	var sizeBytes int64
	if err := te.database.SQL().QueryRow(
		`SELECT repo_id, model_type, source, size_bytes FROM models WHERE local_path = ?`,
		outDir,
	).Scan(&repoID, &modelType, &source, &sizeBytes); err != nil {
		t.Fatalf("expected fused model registered in models table: %v", err)
	}
	if source != model.SourceFused || repoID != "Qwen2.5-Fused" || modelType != "qwen2" || sizeBytes <= 0 {
		t.Fatalf("unexpected fused model row: repoID=%q modelType=%q source=%q sizeBytes=%d", repoID, modelType, source, sizeBytes)
	}
}

func TestCompareBaseVsLoRA_BaseFailureSkipsAdapter(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "cmp-fail", map[string]string{
		"adapter_config.json":          `{"lora_layers": 16}`,
		"0000200_adapters.safetensors": "w200",
	})
	rec, err := te.svc.ImportExternal("失败短路测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}
	var calls int
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		calls++
		onLine("stdout", `{"event":"error","message":"OutOfMemoryError: metal oom"}`)
		return errors.New("exit status 1")
	}

	_, err = te.svc.CompareBaseVsLoRA(context.Background(), CompareRequest{
		AdapterID: rec.ID,
		Prompt:    "hello",
	}, nil)
	if err == nil {
		t.Fatal("expected error when base compare fails")
	}
	if calls != 1 {
		t.Fatalf("expected adapter step skipped when base fails, got %d calls", calls)
	}
	if te.tasks.Active() != nil {
		t.Fatalf("expected heavy lock released after failure, got %+v", te.tasks.Active())
	}
}

func TestStartFuse_FailureMarksJobFailed(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "fuse-fail", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	rec, err := te.svc.ImportExternal("融合失败测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		onLine("stderr", "RuntimeError: kIOReturnOutOfMemory")
		return errors.New("exit status 1")
	}

	jobID, err := te.svc.StartFuse(context.Background(), FuseRequest{
		AdapterID: rec.ID,
		OutputDir: filepath.Join(t.TempDir(), "fused-fail"),
	})
	if err != nil {
		t.Fatalf("StartFuse failed: %v", err)
	}
	waitHeavyIdle(t, te.tasks)

	var status, errSummary string
	if err := te.database.SQL().QueryRow(
		`SELECT status, COALESCE(error_summary, '') FROM export_jobs WHERE id = ?`,
		jobID,
	).Scan(&status, &errSummary); err != nil {
		t.Fatalf("query export_jobs failed: %v", err)
	}
	if status != "failed" || errSummary == "" {
		t.Fatalf("expected failed export job with error summary, got status=%q summary=%q", status, errSummary)
	}
}

func TestCompareBaseVsLoRA_DashPrefixedPromptUsesEqualsForm(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "cmp-dash", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	rec, err := te.svc.ImportExternal("短横线提示词测试", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	var calls [][]string
	te.svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error {
		calls = append(calls, append([]string(nil), spec.Args...))
		onLine("stdout", `{"event":"result","text":"ok","reasoning":"","duration_ms":10,"tok_per_sec":5.0}`)
		return nil
	}

	cases := []struct {
		name   string
		system string
		prompt string
	}{
		{name: "leading-dash", system: "- 系统规则", prompt: "- 列出三条建议"},
		{name: "double-dash-flag", system: "--system-literal", prompt: "--help"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls = nil
			if _, err := te.svc.CompareBaseVsLoRA(context.Background(), CompareRequest{
				AdapterID:    rec.ID,
				SystemPrompt: tc.system,
				Prompt:       tc.prompt,
				Temperature:  0.2,
				MaxTokens:    64,
			}, nil); err != nil {
				t.Fatalf("CompareBaseVsLoRA failed: %v", err)
			}
			if len(calls) != 2 {
				t.Fatalf("expected 2 calls, got %d", len(calls))
			}
			wantSys := "--system=" + tc.system
			wantPrompt := "--prompt=" + tc.prompt
			for i, args := range calls {
				var gotSys, gotPrompt bool
				for _, a := range args {
					if a == "--system" || a == "--prompt" || a == "--model" || a == "--adapter" {
						t.Fatalf("call[%d] must use --flag=val form, got separate flag %q in %v", i, a, args)
					}
					if a == wantSys {
						gotSys = true
					}
					if a == wantPrompt {
						gotPrompt = true
					}
				}
				if !gotSys || !gotPrompt {
					t.Fatalf("call[%d] missing expected equals-form args (%q, %q): %v", i, wantSys, wantPrompt, args)
				}
			}
		})
	}
}

func TestDeleteAdapter_RejectsProtectedPaths(t *testing.T) {
	te := setupTestEnv(t)
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	protectedPaths := []string{
		"/",
		home,
		filepath.Dir(home),
		te.paths.AppSupportDir,
		filepath.Dir(te.paths.AppSupportDir),
		te.paths.DefaultArtifactsDir,
	}
	for i, p := range protectedPaths {
		id := "protected-ad-" + string(rune('a'+i))
		if _, err := te.database.SQL().Exec(
			`INSERT INTO adapters (id, name, base_model_id, adapter_path, best_checkpoint, created_at)
			 VALUES (?, ?, ?, ?, '', ?)`,
			id, "protected", te.baseID, p, time.Now().Unix(),
		); err != nil {
			t.Fatalf("insert protected adapter %q: %v", p, err)
		}
		if err := te.svc.DeleteAdapter(id, true); err == nil {
			t.Fatalf("expected DeleteAdapter(%q, true) to fail", p)
		}
		var count int
		if err := te.database.SQL().QueryRow(`SELECT COUNT(*) FROM adapters WHERE id = ?`, id).Scan(&count); err != nil {
			t.Fatal(err)
		}
		if count != 1 {
			t.Fatalf("expected adapter row %q kept when deletion rejected", id)
		}
	}
}

func TestStartFuse_OutputDirSafetyGuards(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "fuse-guard", map[string]string{
		"adapter_config.json":  `{"lora_layers": 8}`,
		"adapters.safetensors": "final",
	})
	rec, err := te.svc.ImportExternal("融合守卫", te.baseID, adapterDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}

	nonEmptyDir := t.TempDir()
	writeFile(t, filepath.Join(nonEmptyDir, "existing.txt"), "keep-me")

	badOutputs := []struct {
		name string
		dir  string
	}{
		{name: "root", dir: "/"},
		{name: "app_support_ancestor", dir: filepath.Dir(te.paths.AppSupportDir)},
		{name: "artifacts_root", dir: te.paths.DefaultArtifactsDir},
		{name: "base_model_dir", dir: te.baseDir},
		{name: "adapter_dir", dir: adapterDir},
		{name: "adapter_child", dir: filepath.Join(adapterDir, "nested")},
		{name: "non_empty_dir", dir: nonEmptyDir},
	}

	for _, tc := range badOutputs {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := te.svc.StartFuse(context.Background(), FuseRequest{
				BaseModelID: te.baseID,
				AdapterID:   rec.ID,
				OutputDir:   tc.dir,
			}); err == nil {
				t.Fatalf("expected StartFuse to reject OutputDir %q", tc.dir)
			}
		})
	}
	if te.tasks.Active() != nil {
		t.Fatalf("heavy task lock must not be acquired on rejected OutputDir: %+v", te.tasks.Active())
	}
}

func insertTestRunWithAdapter(t *testing.T, te *testEnv, runID, adapterID, name, adapterDir, bestCkpt string) {
	t.Helper()
	now := time.Now().Unix()
	if _, err := te.database.SQL().Exec(
		`INSERT INTO training_runs (id, name, base_model_id, adapter_dir, config_yaml, mode, status, started_at)
		 VALUES (?, ?, ?, ?, '', 'lora', 'stopped', ?)`,
		runID, name, te.baseID, adapterDir, now,
	); err != nil {
		t.Fatalf("insert training_run %q failed: %v", runID, err)
	}
	if _, err := te.database.SQL().Exec(
		`INSERT INTO adapters (id, name, run_id, base_model_id, adapter_path, best_checkpoint, notes, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, '', ?)`,
		adapterID, name, runID, te.baseID, adapterDir, bestCkpt, now,
	); err != nil {
		t.Fatalf("insert adapter %q failed: %v", adapterID, err)
	}
}

func insertMetric(t *testing.T, te *testEnv, runID string, step int, split string, loss float64) {
	t.Helper()
	if _, err := te.database.SQL().Exec(
		`INSERT INTO training_metrics (run_id, step, split, loss, ts) VALUES (?, ?, ?, ?, ?)`,
		runID, step, split, loss, time.Now().Unix(),
	); err != nil {
		t.Fatalf("insert metric run=%s step=%d split=%s loss=%v failed: %v", runID, step, split, loss, err)
	}
}

func TestList_EnrichesCheckpointsWithMetricsAndRank(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "run-metrics", map[string]string{
		"adapter_config.json":          `{"lora_layers": 16}`,
		"0000200_adapters.safetensors": "w200",
		"0000400_adapters.safetensors": "w400",
		"0000600_adapters.safetensors": "w600",
		"0000800_adapters.safetensors": "w800",
		"0001000_adapters.safetensors": "w1000",
		"0001200_adapters.safetensors": "w1200",
		"adapters.safetensors":         "final",
	})
	insertTestRunWithAdapter(t, te, "run-1", "ad-1", "指标排名测试", adapterDir, "adapters.safetensors")

	// 插入验证与训练损失；step 400 与 step 1000 相同验证损失测试并列按步数较小者优先；step 600 重复记录取最新值；step 1200 缺失验证损失。
	insertMetric(t, te, "run-1", 200, "train", 2.41)
	insertMetric(t, te, "run-1", 200, "val", 2.259)
	insertMetric(t, te, "run-1", 400, "val", 2.174)
	insertMetric(t, te, "run-1", 400, "train", 2.20)
	insertMetric(t, te, "run-1", 600, "val", 2.900)
	insertMetric(t, te, "run-1", 600, "val", 2.321) // 最新值覆盖旧值
	insertMetric(t, te, "run-1", 800, "val", 2.152) // Rank 1
	insertMetric(t, te, "run-1", 800, "train", 2.08)
	insertMetric(t, te, "run-1", 1000, "val", 2.174) // 与 400 并列，步数更大 -> Rank 3
	insertMetric(t, te, "run-1", 1200, "train", 2.01)

	list, err := te.svc.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if len(list) != 1 {
		t.Fatalf("expected 1 adapter, got %d", len(list))
	}

	byName := make(map[string]CheckpointInfo, len(list[0].Checkpoints))
	for _, c := range list[0].Checkpoints {
		byName[c.Filename] = c
	}

	checkRank := func(name string, wantRank int, wantVal *float64, wantTrain *float64) {
		t.Helper()
		got, ok := byName[name]
		if !ok {
			t.Fatalf("missing checkpoint %s", name)
		}
		if got.Rank != wantRank {
			t.Fatalf("%s rank mismatch: got=%d want=%d", name, got.Rank, wantRank)
		}
		if (got.ValLoss == nil) != (wantVal == nil) || (wantVal != nil && *got.ValLoss != *wantVal) {
			t.Fatalf("%s val_loss mismatch: got=%v want=%v", name, got.ValLoss, wantVal)
		}
		if (got.TrainLoss == nil) != (wantTrain == nil) || (wantTrain != nil && *got.TrainLoss != *wantTrain) {
			t.Fatalf("%s train_loss mismatch: got=%v want=%v", name, got.TrainLoss, wantTrain)
		}
	}
	f := func(v float64) *float64 { return &v }

	checkRank("0000800_adapters.safetensors", 1, f(2.152), f(2.08))
	checkRank("0000400_adapters.safetensors", 2, f(2.174), f(2.20))
	checkRank("0001000_adapters.safetensors", 3, f(2.174), nil)
	checkRank("0000200_adapters.safetensors", 4, f(2.259), f(2.41))
	checkRank("0000600_adapters.safetensors", 5, f(2.321), nil)
	checkRank("0001200_adapters.safetensors", 0, nil, f(2.01))
	checkRank("adapters.safetensors", 0, nil, nil)
}

func TestPruneCheckpointsKeepTop_KeepsTop3FinalAndUnevaluated(t *testing.T) {
	te := setupTestEnv(t)
	adapterDir := makeAdapterDir(t, t.TempDir(), "prune-top3", map[string]string{
		"adapter_config.json":          `{"lora_layers": 16}`,
		"0000200_adapters.safetensors": "22222",      // val 2.259 -> Rank 4 (del)
		"0000400_adapters.safetensors": "4444",       // val 2.183 -> Rank 3 (keep)
		"0000600_adapters.safetensors": "6666666",    // val 2.321 -> Rank 5 (del)
		"0000800_adapters.safetensors": "88888888",   // val 2.152 -> Rank 1 (keep)
		"0001000_adapters.safetensors": "1010101010", // val 2.174 -> Rank 2 (keep)
		"0001200_adapters.safetensors": "121212",     // 无 val_loss (keep)
		"adapters.safetensors":         "final",      // final (keep when keepFinal=true)
	})
	insertTestRunWithAdapter(t, te, "run-prune", "ad-prune", "清理Top3", adapterDir, "adapters.safetensors")
	insertMetric(t, te, "run-prune", 200, "val", 2.259)
	insertMetric(t, te, "run-prune", 400, "val", 2.183)
	insertMetric(t, te, "run-prune", 600, "val", 2.321)
	insertMetric(t, te, "run-prune", 800, "val", 2.152)
	insertMetric(t, te, "run-prune", 1000, "val", 2.174)

	res, err := te.svc.PruneCheckpointsKeepTop("ad-prune", 3, true)
	if err != nil {
		t.Fatalf("PruneCheckpointsKeepTop failed: %v", err)
	}
	wantDeleted := []string{"0000200_adapters.safetensors", "0000600_adapters.safetensors"}
	if !reflect.DeepEqual(res.Deleted, wantDeleted) {
		t.Fatalf("deleted mismatch: got=%v want=%v", res.Deleted, wantDeleted)
	}
	if res.KeptCount != 5 {
		t.Fatalf("expected KeptCount=5, got %d", res.KeptCount)
	}
	wantFreed := int64(len("22222") + len("6666666"))
	if res.FreedBytes != wantFreed {
		t.Fatalf("expected FreedBytes=%d, got %d", wantFreed, res.FreedBytes)
	}

	for _, name := range wantDeleted {
		if _, err := os.Stat(filepath.Join(adapterDir, name)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected %s deleted, stat err=%v", name, err)
		}
	}
	for _, keep := range []string{
		"0000400_adapters.safetensors",
		"0000800_adapters.safetensors",
		"0001000_adapters.safetensors",
		"0001200_adapters.safetensors",
		"adapters.safetensors",
		"adapter_config.json",
	} {
		if _, err := os.Stat(filepath.Join(adapterDir, keep)); err != nil {
			t.Fatalf("expected %s kept, stat err=%v", keep, err)
		}
	}
}

func TestPruneCheckpointsKeepTop_NoOpAndKeepFinalFalse(t *testing.T) {
	te := setupTestEnv(t)

	// 1. 外部导入（无 run_id / val_loss）：安全无操作，不删除任何文件（即使 keepFinal=false）
	extDir := makeAdapterDir(t, t.TempDir(), "ext-no-metrics", map[string]string{
		"adapter_config.json":          `{"lora_layers": 8}`,
		"0000100_adapters.safetensors": "w100",
		"0000200_adapters.safetensors": "w200",
		"0000300_adapters.safetensors": "w300",
		"0000400_adapters.safetensors": "w400",
		"adapters.safetensors":         "final",
	})
	extRec, err := te.svc.ImportExternal("外部无指标", te.baseID, extDir, "")
	if err != nil {
		t.Fatalf("ImportExternal failed: %v", err)
	}
	extRes, err := te.svc.PruneCheckpointsKeepTop(extRec.ID, 3, false)
	if err != nil {
		t.Fatalf("PruneCheckpointsKeepTop external failed: %v", err)
	}
	if len(extRes.Deleted) != 0 || extRes.FreedBytes != 0 || extRes.KeptCount != 5 {
		t.Fatalf("expected no-op for external adapter, got %+v", extRes)
	}

	// 2. 评估步数 <= 3：保留全部评估检查点；keepFinal=true 时无删除
	smallDir := makeAdapterDir(t, t.TempDir(), "small-metrics", map[string]string{
		"adapter_config.json":          `{"lora_layers": 8}`,
		"0000100_adapters.safetensors": "w100",
		"0000200_adapters.safetensors": "w200",
		"adapters.safetensors":         "final",
	})
	insertTestRunWithAdapter(t, te, "run-small", "ad-small", "少量检查点", smallDir, "adapters.safetensors")
	insertMetric(t, te, "run-small", 100, "val", 2.5)
	insertMetric(t, te, "run-small", 200, "val", 2.1)

	resKeepFinal, err := te.svc.PruneCheckpointsKeepTop("ad-small", 3, true)
	if err != nil {
		t.Fatalf("PruneCheckpointsKeepTop small keepFinal=true failed: %v", err)
	}
	if len(resKeepFinal.Deleted) != 0 || resKeepFinal.KeptCount != 3 || resKeepFinal.FreedBytes != 0 {
		t.Fatalf("expected no-op when ranked<=3 and keepFinal=true, got %+v", resKeepFinal)
	}

	// 3. keepFinal=false 时删除 final 并把 best_checkpoint 更新为 Rank #1（步数 200）
	resDropFinal, err := te.svc.PruneCheckpointsKeepTop("ad-small", 3, false)
	if err != nil {
		t.Fatalf("PruneCheckpointsKeepTop small keepFinal=false failed: %v", err)
	}
	if !reflect.DeepEqual(resDropFinal.Deleted, []string{"adapters.safetensors"}) || resDropFinal.KeptCount != 2 {
		t.Fatalf("expected final dropped and 2 kept, got %+v", resDropFinal)
	}
	if resDropFinal.FreedBytes != int64(len("final")) {
		t.Fatalf("expected FreedBytes=%d, got %d", len("final"), resDropFinal.FreedBytes)
	}
	list, err := te.svc.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	for _, a := range list {
		if a.ID == "ad-small" && a.BestCheckpoint != "0000200_adapters.safetensors" {
			t.Fatalf("expected best_checkpoint updated to 0000200_adapters.safetensors, got %q", a.BestCheckpoint)
		}
	}
}
