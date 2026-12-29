package env

import (
	"bytes"
	"context"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"mlx-workbench/internal/config"
)

const (
	// CacheIDLegacyTTSVenv 为已移除的旧版 Kokoro TTS 独立虚拟环境。
	CacheIDLegacyTTSVenv = "legacy_tts_venv"
	// CacheIDHFIncomplete 为 HF 缓存中下载中断的残缺模型目录、未完成临时文件与锁文件。
	CacheIDHFIncomplete = "hf_incomplete"
	// CacheIDUVCache 为 uv 包下载缓存。
	CacheIDUVCache = "uv_cache"
	// CacheIDTTSOutputs 为 artifacts/tts 下的临时合成音频文件。
	CacheIDTTSOutputs = "tts_outputs"
)

// CacheCleanupOptions 描述扫描与清理缓存时由上层提供的动态路径与引用集合。
type CacheCleanupOptions struct {
	HFCacheDirs      []string
	IncompleteHFDirs []string
	ReferencedPaths  []string
}

// CacheItem 描述一类可安全清理的缓存项。
type CacheItem struct {
	ID          string   `json:"id"`
	Label       string   `json:"label"`
	Description string   `json:"description"`
	SizeBytes   int64    `json:"size_bytes"`
	ItemCount   int      `json:"item_count"`
	Safe        bool     `json:"safe"`
	Paths       []string `json:"paths,omitempty"`
}

// CacheScanReport 描述一次缓存扫描的汇总结果。
type CacheScanReport struct {
	Items      []CacheItem `json:"items"`
	TotalBytes int64       `json:"total_bytes"`
}

// CacheCleanupResult 描述一次缓存清理的结果与实际释放体积。
type CacheCleanupResult struct {
	CleanedIDs   []string `json:"cleaned_ids"`
	FreedBytes   int64    `json:"freed_bytes"`
	RemovedCount int      `json:"removed_count"`
	Warnings     []string `json:"warnings,omitempty"`
}

type hfCleanupTargets struct {
	dirs  []string
	files []string
	bytes int64
}

// ScanCache 只读统计四类确定安全可清理的缓存占用，绝不触碰有效模型权重或共享 blobs。
func (s *Service) ScanCache(ctx context.Context, opts CacheCleanupOptions) (CacheScanReport, error) {
	items := make([]CacheItem, 0, 4)
	var total int64

	// 1. 旧版废弃 tts-venv（Kokoro 已移除）
	legacyDir, legacyBytes := s.scanLegacyTTSVenv()
	legacyItem := CacheItem{
		ID:          CacheIDLegacyTTSVenv,
		Label:       "旧版废弃语音环境（tts-venv）",
		Description: "早期内置 Kokoro TTS 遗留虚拟环境，现已改用 Qwen3-TTS，可安全删除。",
		SizeBytes:   legacyBytes,
		Safe:        true,
	}
	if legacyDir != "" {
		legacyItem.ItemCount = 1
		legacyItem.Paths = []string{legacyDir}
	}
	items = append(items, legacyItem)
	total += legacyItem.SizeBytes

	// 2. HF 残缺下载目录、*.incomplete / *.part 与 .locks 残留
	hfTargets := s.scanHFIncompleteTargets(opts)
	hfPaths := make([]string, 0, len(hfTargets.dirs)+len(hfTargets.files))
	hfPaths = append(hfPaths, hfTargets.dirs...)
	hfPaths = append(hfPaths, hfTargets.files...)
	hfItem := CacheItem{
		ID:          CacheIDHFIncomplete,
		Label:       "HF 中断下载与锁残留",
		Description: "扫描已跳过的残缺 models--* 目录、.incomplete / .part 临时文件与 .locks 锁文件（不触碰共享 blobs/ 与有效模型）。",
		SizeBytes:   hfTargets.bytes,
		ItemCount:   len(hfPaths),
		Safe:        true,
		Paths:       hfPaths,
	}
	items = append(items, hfItem)
	total += hfItem.SizeBytes

	// 3. uv 包下载缓存
	uvDir, uvBytes := s.scanUVCache(ctx)
	uvItem := CacheItem{
		ID:          CacheIDUVCache,
		Label:       "uv 包下载缓存",
		Description: "Python 依赖包 wheel 下载缓存，清理后下次新建环境时会自动重新下载。",
		SizeBytes:   uvBytes,
		Safe:        true,
	}
	if uvDir != "" && uvBytes > 0 {
		uvItem.ItemCount = 1
		uvItem.Paths = []string{uvDir}
	}
	items = append(items, uvItem)
	total += uvItem.SizeBytes

	// 4. 临时 TTS 合成音频
	ttsFiles, ttsBytes := s.scanTTSOutputs()
	ttsItem := CacheItem{
		ID:          CacheIDTTSOutputs,
		Label:       "临时 TTS 合成音频",
		Description: "语音合成生成的历史临时 WAV 文件，清理时保留目录本身。",
		SizeBytes:   ttsBytes,
		ItemCount:   len(ttsFiles),
		Safe:        true,
		Paths:       ttsFiles,
	}
	items = append(items, ttsItem)
	total += ttsItem.SizeBytes

	return CacheScanReport{
		Items:      items,
		TotalBytes: total,
	}, nil
}

// CleanCache 重新扫描并按白名单清理选中的安全缓存项；selectedIDs 为空时清理全部安全项。
func (s *Service) CleanCache(ctx context.Context, opts CacheCleanupOptions, selectedIDs []string) (CacheCleanupResult, error) {
	selected := make(map[string]bool, 4)
	if len(selectedIDs) == 0 {
		selected[CacheIDLegacyTTSVenv] = true
		selected[CacheIDHFIncomplete] = true
		selected[CacheIDUVCache] = true
		selected[CacheIDTTSOutputs] = true
	} else {
		for _, id := range selectedIDs {
			cleanID := strings.TrimSpace(id)
			if cleanID != "" {
				selected[cleanID] = true
			}
		}
	}

	res := CacheCleanupResult{
		CleanedIDs: []string{},
	}

	if selected[CacheIDLegacyTTSVenv] {
		legacyDir, legacyBytes := s.scanLegacyTTSVenv()
		if legacyDir != "" {
			if err := os.RemoveAll(legacyDir); err != nil {
				res.Warnings = append(res.Warnings, fmt.Sprintf("清理 tts-venv 失败：%v", err))
			} else {
				res.CleanedIDs = append(res.CleanedIDs, CacheIDLegacyTTSVenv)
				res.FreedBytes += legacyBytes
				res.RemovedCount++
			}
		}
	}

	if selected[CacheIDHFIncomplete] {
		targets := s.scanHFIncompleteTargets(opts)
		removedAny := false
		for _, dir := range targets.dirs {
			if err := os.RemoveAll(dir); err != nil {
				res.Warnings = append(res.Warnings, fmt.Sprintf("删除残缺模型目录失败（%s）：%v", filepath.Base(dir), err))
				continue
			}
			removedAny = true
			res.RemovedCount++
		}
		for _, f := range targets.files {
			if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
				res.Warnings = append(res.Warnings, fmt.Sprintf("删除缓存临时文件失败（%s）：%v", filepath.Base(f), err))
				continue
			}
			removedAny = true
			res.RemovedCount++
		}
		if removedAny {
			res.CleanedIDs = append(res.CleanedIDs, CacheIDHFIncomplete)
			res.FreedBytes += targets.bytes
		}
	}

	if selected[CacheIDUVCache] {
		uvDir, uvBytes := s.scanUVCache(ctx)
		if uvDir != "" && uvBytes > 0 {
			if err := s.cleanUVCache(ctx); err != nil {
				res.Warnings = append(res.Warnings, fmt.Sprintf("清理 uv 缓存失败：%v", err))
			} else {
				res.CleanedIDs = append(res.CleanedIDs, CacheIDUVCache)
				res.FreedBytes += uvBytes
				res.RemovedCount++
			}
		}
	}

	if selected[CacheIDTTSOutputs] {
		ttsFiles, ttsBytes := s.scanTTSOutputs()
		removedAny := false
		for _, f := range ttsFiles {
			if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
				res.Warnings = append(res.Warnings, fmt.Sprintf("删除临时音频失败（%s）：%v", filepath.Base(f), err))
				continue
			}
			removedAny = true
			res.RemovedCount++
		}
		if removedAny {
			res.CleanedIDs = append(res.CleanedIDs, CacheIDTTSOutputs)
			res.FreedBytes += ttsBytes
		}
	}

	return res, nil
}

func (s *Service) scanLegacyTTSVenv() (string, int64) {
	if strings.TrimSpace(s.paths.RuntimeDir) == "" {
		return "", 0
	}
	target := filepath.Clean(filepath.Join(s.paths.RuntimeDir, "tts-venv"))
	if s.paths.IsProtectedPath(target) {
		return "", 0
	}
	info, err := os.Lstat(target)
	if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return "", 0
	}
	return target, dirRegularBytes(target)
}

func (s *Service) scanHFIncompleteTargets(opts CacheCleanupOptions) hfCleanupTargets {
	goos := s.effectiveGOOS()
	roots := make([]string, 0, len(opts.HFCacheDirs))
	seenRoots := make(map[string]struct{}, len(opts.HFCacheDirs))
	for _, r := range opts.HFCacheDirs {
		trimmed := strings.TrimSpace(r)
		if trimmed == "" {
			continue
		}
		cleanRoot := filepath.Clean(trimmed)
		if abs, err := filepath.Abs(cleanRoot); err == nil {
			cleanRoot = filepath.Clean(abs)
		}
		if _, dup := seenRoots[cleanRoot]; dup {
			continue
		}
		seenRoots[cleanRoot] = struct{}{}
		roots = append(roots, cleanRoot)
	}

	refPaths := make([]string, 0, len(opts.ReferencedPaths))
	for _, rp := range opts.ReferencedPaths {
		trimmed := strings.TrimSpace(rp)
		if trimmed == "" {
			continue
		}
		cleanRP := filepath.Clean(trimmed)
		if abs, err := filepath.Abs(cleanRP); err == nil {
			cleanRP = filepath.Clean(abs)
		}
		refPaths = append(refPaths, cleanRP)
	}

	var out hfCleanupTargets
	seenDirs := make(map[string]struct{})
	for _, rawDir := range opts.IncompleteHFDirs {
		trimmed := strings.TrimSpace(rawDir)
		if trimmed == "" {
			continue
		}
		cleanDir := filepath.Clean(trimmed)
		if abs, err := filepath.Abs(cleanDir); err == nil {
			cleanDir = filepath.Clean(abs)
		}
		if _, dup := seenDirs[cleanDir]; dup {
			continue
		}
		base := filepath.Base(cleanDir)
		if !strings.HasPrefix(base, "models--") {
			continue
		}
		if s.paths.IsProtectedPath(cleanDir) {
			continue
		}
		// 必须直接位于某个已知 HF 缓存根目录下，防止越界误删。
		parent := filepath.Clean(filepath.Dir(cleanDir))
		if _, ok := seenRoots[parent]; !ok {
			continue
		}
		// 若被 SQLite models 表引用（或其祖先），绝对跳过。
		referenced := false
		for _, rp := range refPaths {
			if config.IsSameOrAncestorForOS(goos, cleanDir, rp) {
				referenced = true
				break
			}
		}
		if referenced {
			continue
		}
		info, err := os.Lstat(cleanDir)
		if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
			continue
		}
		seenDirs[cleanDir] = struct{}{}
		out.dirs = append(out.dirs, cleanDir)
		out.bytes += dirRegularBytes(cleanDir)
	}

	for _, root := range roots {
		// 1) blobs/ 下严格匹配 *.incomplete 与 *.part 的未完成临时文件
		blobsDir := filepath.Join(root, "blobs")
		if info, err := os.Stat(blobsDir); err == nil && info.IsDir() {
			_ = filepath.WalkDir(blobsDir, func(p string, d fs.DirEntry, walkErr error) error {
				if walkErr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
					return nil
				}
				low := strings.ToLower(d.Name())
				if strings.HasSuffix(low, ".incomplete") || strings.HasSuffix(low, ".part") {
					if fi, err := d.Info(); err == nil {
						out.files = append(out.files, p)
						out.bytes += fi.Size()
					}
				}
				return nil
			})
		}
		// 2) .locks/ 下的陈旧锁文件
		locksDir := filepath.Join(root, ".locks")
		if info, err := os.Stat(locksDir); err == nil && info.IsDir() {
			_ = filepath.WalkDir(locksDir, func(p string, d fs.DirEntry, walkErr error) error {
				if walkErr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
					return nil
				}
				if fi, err := d.Info(); err == nil {
					out.files = append(out.files, p)
					out.bytes += fi.Size()
				}
				return nil
			})
		}
	}

	return out
}

func (s *Service) scanTTSOutputs() ([]string, int64) {
	dir := strings.TrimSpace(s.paths.TTSOutputsDir)
	if dir == "" {
		return nil, 0
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, 0
	}
	var (
		files []string
		total int64
	)
	for _, entry := range entries {
		if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
			continue
		}
		full := filepath.Join(dir, entry.Name())
		if fi, err := entry.Info(); err == nil && fi.Mode().IsRegular() {
			files = append(files, full)
			total += fi.Size()
		}
	}
	return files, total
}

func (s *Service) scanUVCache(ctx context.Context) (string, int64) {
	var (
		cacheDir string
		err      error
	)
	if s.uvCacheDirFn != nil {
		cacheDir, err = s.uvCacheDirFn(ctx)
	} else {
		uvPath, _ := s.resolveUV("")
		if strings.TrimSpace(uvPath) == "" {
			return "", 0
		}
		var stdout bytes.Buffer
		cmd := exec.CommandContext(ctx, uvPath, "cache", "dir")
		cmd.Stdout = &stdout
		err = cmd.Run()
		if err == nil {
			cacheDir = strings.TrimSpace(stdout.String())
		}
	}
	if err != nil || cacheDir == "" {
		return "", 0
	}
	cleanDir := filepath.Clean(cacheDir)
	if s.paths.IsProtectedPath(cleanDir) {
		return "", 0
	}
	info, statErr := os.Stat(cleanDir)
	if statErr != nil || !info.IsDir() {
		return "", 0
	}
	return cleanDir, dirUVCacheBytes(cleanDir)
}

// dirUVCacheBytes 统计 uv 缓存目录体积，忽略 uv cache clean 会故意保留的顶层 CACHEDIR.TAG 与 .lock 标记文件。
func dirUVCacheBytes(root string) int64 {
	var total int64
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if filepath.Dir(p) == root {
			name := d.Name()
			if name == "CACHEDIR.TAG" || name == ".lock" {
				return nil
			}
		}
		if info, ierr := d.Info(); ierr == nil && info.Mode().IsRegular() {
			total += info.Size()
		}
		return nil
	})
	return total
}

func (s *Service) cleanUVCache(ctx context.Context) error {
	if s.uvCacheCleanFn != nil {
		return s.uvCacheCleanFn(ctx)
	}
	uvPath, _ := s.resolveUV("")
	if strings.TrimSpace(uvPath) == "" {
		return fmt.Errorf("未找到 uv 可执行文件")
	}
	cmd := exec.CommandContext(ctx, uvPath, "cache", "clean")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}

// dirRegularBytes 只累加目录内常规文件的字节数，不跟随软链接（防止把共享 blobs/ 计入残缺目录体积）。
func dirRegularBytes(root string) int64 {
	var total int64
	_ = filepath.WalkDir(root, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if info, ierr := d.Info(); ierr == nil && info.Mode().IsRegular() {
			total += info.Size()
		}
		return nil
	})
	return total
}
