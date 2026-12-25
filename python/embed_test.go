package python

import (
	"crypto/sha256"
	"encoding/json"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"testing"
	"time"
)

func TestSyncScripts_WritesSkipsAndOverwrites(t *testing.T) {
	dest := filepath.Join(t.TempDir(), "scripts")

	if err := SyncScripts(dest); err != nil {
		t.Fatalf("first SyncScripts failed: %v", err)
	}

	// 验证新增的 PyTorch 后端脚本均已内嵌并同步。
	requiredScripts := []string{
		"runtime_probe.py",
		"torch_train_helper.py",
		"torch_fuse_helper.py",
		"torch_server_helper.py",
		"compare_helper.py",
	}
	for _, script := range requiredScripts {
		if _, err := os.Stat(filepath.Join(dest, script)); err != nil {
			t.Fatalf("expected embedded script %s to exist in destDir: %v", script, err)
		}
	}

	probePath := filepath.Join(dest, "runtime_probe.py")
	content, err := os.ReadFile(probePath)
	if err != nil {
		t.Fatalf("expected runtime_probe.py to exist: %v", err)
	}
	if len(content) == 0 {
		t.Fatal("expected non-empty runtime_probe.py")
	}
	info, err := os.Stat(probePath)
	if err != nil {
		t.Fatalf("stat failed: %v", err)
	}
	if info.Mode().Perm() != 0o644 {
		t.Fatalf("expected mode 0644, got %o", info.Mode().Perm())
	}
	wantSum := sha256.Sum256(content)

	// 二次同步内容一致应跳过写入（mtime 不变）
	oldTime := time.Now().Add(-2 * time.Minute).Truncate(time.Second)
	if err := os.Chtimes(probePath, oldTime, oldTime); err != nil {
		t.Fatalf("chtimes failed: %v", err)
	}
	if err := SyncScripts(dest); err != nil {
		t.Fatalf("second SyncScripts failed: %v", err)
	}
	infoAfterSkip, err := os.Stat(probePath)
	if err != nil {
		t.Fatalf("stat after skip failed: %v", err)
	}
	if !infoAfterSkip.ModTime().Equal(oldTime) {
		t.Fatalf("expected matching script to be skipped (mtime unchanged), before=%v after=%v", oldTime, infoAfterSkip.ModTime())
	}

	// 篡改后再次同步应覆盖恢复
	if err := os.WriteFile(probePath, []byte("# stale"), 0o644); err != nil {
		t.Fatalf("overwrite stale file failed: %v", err)
	}
	if err := SyncScripts(dest); err != nil {
		t.Fatalf("third SyncScripts failed: %v", err)
	}
	restored, err := os.ReadFile(probePath)
	if err != nil {
		t.Fatalf("read restored failed: %v", err)
	}
	if sha256.Sum256(restored) != wantSum {
		t.Fatal("expected stale script to be overwritten with embedded content")
	}

	// 不应遗留临时文件，且同步文件集合与内嵌 *.py 完全一致
	embeddedEntries, err := fs.ReadDir(scriptsFS, ".")
	if err != nil {
		t.Fatalf("read embedded scriptsFS failed: %v", err)
	}
	var wantNames []string
	for _, e := range embeddedEntries {
		if !e.IsDir() {
			wantNames = append(wantNames, e.Name())
		}
	}
	sort.Strings(wantNames)

	entries, err := os.ReadDir(dest)
	if err != nil {
		t.Fatalf("readdir failed: %v", err)
	}
	gotNames := make([]string, 0, len(entries))
	for _, e := range entries {
		gotNames = append(gotNames, e.Name())
	}
	sort.Strings(gotNames)

	if len(gotNames) != len(wantNames) {
		t.Fatalf("unexpected files in destDir: got=%v want=%v", gotNames, wantNames)
	}
	for i := range wantNames {
		if gotNames[i] != wantNames[i] {
			t.Fatalf("unexpected file in destDir: got=%v want=%v", gotNames, wantNames)
		}
		wantData, err := scriptsFS.ReadFile(wantNames[i])
		if err != nil {
			t.Fatalf("read embedded %s failed: %v", wantNames[i], err)
		}
		gotPath := filepath.Join(dest, gotNames[i])
		gotData, err := os.ReadFile(gotPath)
		if err != nil {
			t.Fatalf("read synced %s failed: %v", gotNames[i], err)
		}
		if sha256.Sum256(gotData) != sha256.Sum256(wantData) {
			t.Fatalf("checksum mismatch for %s", gotNames[i])
		}
		fi, err := os.Stat(gotPath)
		if err != nil {
			t.Fatalf("stat %s failed: %v", gotNames[i], err)
		}
		if fi.Mode().Perm() != 0o644 {
			t.Fatalf("expected mode 0644 for %s, got %o", gotNames[i], fi.Mode().Perm())
		}
	}
}

func TestRuntimeProbeJSONOutput(t *testing.T) {
	out, err := exec.Command("python3", "runtime_probe.py").Output()
	if err != nil {
		t.Fatalf("running runtime_probe.py failed: %v", err)
	}
	var payload map[string]any
	if err := json.Unmarshal(out, &payload); err != nil {
		t.Fatalf("invalid JSON from runtime_probe.py: %v (raw=%q)", err, string(out))
	}
	stringKeys := []string{
		"python_version",
		"arch",
		"mlx_version",
		"mlx_lm_version",
		"hf_hub_version",
		"transformers_version",
		"torch_version",
		"rocm_version",
		"bitsandbytes_version",
		"peft_version",
		"trl_version",
		"gguf_version",
		"device_name",
		"backend_error",
	}
	for _, k := range stringKeys {
		raw, ok := payload[k]
		if !ok {
			t.Fatalf("missing key %q in runtime_probe output: %+v", k, payload)
		}
		v, isStr := raw.(string)
		if !isStr {
			t.Fatalf("expected key %q to be string, got %T (%v)", k, raw, raw)
		}
		if (k == "python_version" || k == "arch") && v == "" {
			t.Fatalf("expected non-empty %q in runtime_probe output: %+v", k, payload)
		}
	}
	boolKeys := []string{
		"cuda_available",
		"xpu_available",
		"dml_available",
	}
	for _, k := range boolKeys {
		raw, ok := payload[k]
		if !ok {
			t.Fatalf("missing key %q in runtime_probe output: %+v", k, payload)
		}
		if _, isBool := raw.(bool); !isBool {
			t.Fatalf("expected key %q to be bool, got %T (%v)", k, raw, raw)
		}
	}
}
