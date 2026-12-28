package env

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"mlx-workbench/internal/config"
)

func TestCacheScanAndClean_RespectsSafetyBoundaries(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}

	// 1. 废弃旧版 tts-venv（应清理）
	legacyTTS := filepath.Join(paths.RuntimeDir, "tts-venv")
	if err := os.MkdirAll(filepath.Join(legacyTTS, "lib"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(legacyTTS, "lib", "old.bin"), make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. 仍在使用的 mlx-venv（绝不能删）
	activeMLX := filepath.Join(paths.MLXVenvDir, "bin")
	if err := os.MkdirAll(activeMLX, 0o755); err != nil {
		t.Fatal(err)
	}
	activeMLXFile := filepath.Join(activeMLX, "python")
	if err := os.WriteFile(activeMLXFile, []byte("keep-mlx"), 0o755); err != nil {
		t.Fatal(err)
	}

	// 3. HF 缓存：有效模型 + 共享 blobs + 残缺模型 + .locks + .incomplete + 被引用的残缺路径（绝不能误删有效内容）
	hfRoot := paths.DefaultHFCacheDir
	sharedBlobDir := filepath.Join(hfRoot, "blobs", "91")
	if err := os.MkdirAll(sharedBlobDir, 0o755); err != nil {
		t.Fatal(err)
	}
	realBlob := filepath.Join(sharedBlobDir, "valid-weights.bin")
	if err := os.WriteFile(realBlob, make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	partBlob := filepath.Join(hfRoot, "blobs", "partial.incomplete")
	if err := os.WriteFile(partBlob, make([]byte, 1024), 0o644); err != nil {
		t.Fatal(err)
	}
	lockDir := filepath.Join(hfRoot, ".locks", "models--Qwen--test")
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		t.Fatal(err)
	}
	lockFile := filepath.Join(lockDir, "abc.lock")
	if err := os.WriteFile(lockFile, []byte("lock"), 0o644); err != nil {
		t.Fatal(err)
	}
	validModelSnap := filepath.Join(hfRoot, "models--org--valid", "snapshots", "aaa")
	if err := os.MkdirAll(validModelSnap, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(validModelSnap, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	incompleteModelDir := filepath.Join(hfRoot, "models--org--broken")
	incompleteSnap := filepath.Join(incompleteModelDir, "snapshots", "bbb")
	if err := os.MkdirAll(incompleteSnap, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(incompleteSnap, "config.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	// 在残缺目录内放置指向共享 blob 的软链接，验证删除残缺目录不会跟着删共享 blob。
	if runtime.GOOS != "windows" {
		_ = os.Symlink(realBlob, filepath.Join(incompleteSnap, "linked.bin"))
	}

	// 被 SQLite 引用的残缺路径（应跳过保护）
	referencedIncomplete := filepath.Join(hfRoot, "models--org--referenced")
	if err := os.MkdirAll(filepath.Join(referencedIncomplete, "snapshots", "ccc"), 0o755); err != nil {
		t.Fatal(err)
	}
	// 越界路径（不在 hfRoot 下，绝不能删除）
	outsideDir := filepath.Join(t.TempDir(), "models--org--outside")
	if err := os.MkdirAll(outsideDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outsideDir, "keep.txt"), []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 4. 临时 TTS 输出音频（应清理文件但保留目录）
	ttsFile := filepath.Join(paths.TTSOutputsDir, "tts-123.wav")
	if err := os.WriteFile(ttsFile, make([]byte, 512), 0o644); err != nil {
		t.Fatal(err)
	}

	// 5. 模拟 uv cache dir 与 uv cache clean
	fakeUVCache := filepath.Join(t.TempDir(), "uv-cache")
	if err := os.MkdirAll(fakeUVCache, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeUVCache, "wheel.whl"), make([]byte, 3072), 0o644); err != nil {
		t.Fatal(err)
	}
	uvCleaned := false

	svc := NewService(paths, nil, config.TokenStore{}, nil)
	svc.uvCacheDirFn = func(ctx context.Context) (string, error) {
		return fakeUVCache, nil
	}
	svc.uvCacheCleanFn = func(ctx context.Context) error {
		uvCleaned = true
		return os.RemoveAll(fakeUVCache)
	}

	opts := CacheCleanupOptions{
		HFCacheDirs:      []string{hfRoot},
		IncompleteHFDirs: []string{incompleteModelDir, referencedIncomplete, outsideDir, filepath.Join(hfRoot, "blobs")},
		ReferencedPaths:  []string{filepath.Join(referencedIncomplete, "snapshots", "ccc")},
	}

	report, err := svc.ScanCache(context.Background(), opts)
	if err != nil {
		t.Fatalf("ScanCache failed: %v", err)
	}
	byID := map[string]CacheItem{}
	for _, item := range report.Items {
		byID[item.ID] = item
	}
	if byID[CacheIDLegacyTTSVenv].SizeBytes < 2048 {
		t.Fatalf("expected legacy_tts_venv >= 2048, got %+v", byID[CacheIDLegacyTTSVenv])
	}
	if byID[CacheIDUVCache].SizeBytes < 3072 {
		t.Fatalf("expected uv_cache >= 3072, got %+v", byID[CacheIDUVCache])
	}
	if byID[CacheIDTTSOutputs].SizeBytes < 512 {
		t.Fatalf("expected tts_outputs >= 512, got %+v", byID[CacheIDTTSOutputs])
	}
	if byID[CacheIDHFIncomplete].SizeBytes < 1024 {
		t.Fatalf("expected hf_incomplete >= 1024, got %+v", byID[CacheIDHFIncomplete])
	}
	for _, p := range byID[CacheIDHFIncomplete].Paths {
		if p == filepath.Join(hfRoot, "blobs") || p == outsideDir || p == referencedIncomplete {
			t.Fatalf("forbidden path included in hf_incomplete: %q", p)
		}
	}

	// 执行一键全部清理
	res, err := svc.CleanCache(context.Background(), opts, nil)
	if err != nil {
		t.Fatalf("CleanCache failed: %v", err)
	}
	if !uvCleaned {
		t.Fatal("expected uv cache clean hook to be invoked")
	}
	if res.FreedBytes < 6000 {
		t.Fatalf("expected FreedBytes >= 6000, got %+v", res)
	}

	// 验证目标已清理
	assertNotExists(t, legacyTTS)
	assertNotExists(t, incompleteModelDir)
	assertNotExists(t, partBlob)
	assertNotExists(t, lockFile)
	assertNotExists(t, ttsFile)

	// 验证受保护内容完好无损
	assertExists(t, activeMLXFile)
	assertExists(t, realBlob)
	assertExists(t, filepath.Join(validModelSnap, "config.json"))
	assertExists(t, filepath.Join(referencedIncomplete, "snapshots", "ccc"))
	assertExists(t, filepath.Join(outsideDir, "keep.txt"))
	assertExists(t, paths.TTSOutputsDir)
}

func assertExists(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("expected %q to still exist, got err: %v", path, err)
	}
}

func assertNotExists(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("expected %q to be deleted, got err: %v", path, err)
	}
}

func TestScanUVCache_IgnoresMarkerFilesOnly(t *testing.T) {
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}
	fakeUVCache := filepath.Join(t.TempDir(), "uv-cache")
	if err := os.MkdirAll(fakeUVCache, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeUVCache, "CACHEDIR.TAG"), make([]byte, 43), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeUVCache, ".lock"), nil, 0o644); err != nil {
		t.Fatal(err)
	}

	svc := NewService(paths, nil, config.TokenStore{}, nil)
	svc.uvCacheDirFn = func(ctx context.Context) (string, error) {
		return fakeUVCache, nil
	}
	report, err := svc.ScanCache(context.Background(), CacheCleanupOptions{})
	if err != nil {
		t.Fatalf("ScanCache failed: %v", err)
	}
	for _, item := range report.Items {
		if item.ID == CacheIDUVCache {
			if item.SizeBytes != 0 || item.ItemCount != 0 {
				t.Fatalf("expected uv_cache with only marker files to report 0/0, got %+v", item)
			}
			return
		}
	}
	t.Fatal("uv_cache item not found in report")
}
