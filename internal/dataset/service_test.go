package dataset

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
)

func newTestService(t *testing.T) (*Service, config.Paths, *db.DB) {
	t.Helper()
	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatalf("EnsureDirs: %v", err)
	}
	store := config.NewStore(paths)
	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatalf("db.Open: %v", err)
	}
	t.Cleanup(func() { _ = database.Close() })

	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	envSvc := env.NewService(paths, store, tokens, nil)
	svc := NewService(paths, store, database, envSvc)
	return svc, paths, database
}

func sha256File(t *testing.T, path string) [32]byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return sha256.Sum256(data)
}

func writeMessagesJSONL(t *testing.T, path string, count int) {
	t.Helper()
	var b strings.Builder
	for i := 0; i < count; i++ {
		line := fmt.Sprintf(`{"messages":[{"role":"user","content":"问题 %d"},{"role":"assistant","content":"回答 %d"}]}`, i, i)
		b.WriteString(line)
		b.WriteByte('\n')
	}
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func countNonBlankLines(t *testing.T, path string) int {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	n := 0
	for _, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n
}

func TestImportSingleFile_SplitAndReproducible(t *testing.T) {
	svc, paths, _ := newTestService(t)
	src := filepath.Join(t.TempDir(), "src.jsonl")
	writeMessagesJSONL(t, src, 20)

	rec1, err := svc.ImportSingleFile("数据集A", src, 90, 10, 0, 42, false)
	if err != nil {
		t.Fatalf("ImportSingleFile 1 failed: %v", err)
	}
	if rec1.TrainCount != 18 || rec1.ValidCount != 2 || rec1.TestCount != 0 {
		t.Fatalf("expected 18/2/0 split, got %d/%d/%d", rec1.TrainCount, rec1.ValidCount, rec1.TestCount)
	}
	if rec1.FormatType != FormatMessages || rec1.Status != "ready" || rec1.PendingCount != 0 {
		t.Fatalf("unexpected record metadata: %+v", rec1)
	}
	if !strings.HasPrefix(rec1.DirPath, paths.DatasetsDir("")) {
		t.Fatalf("expected DirPath under %s, got %s", paths.DatasetsDir(""), rec1.DirPath)
	}
	if _, err := os.Stat(filepath.Join(rec1.DirPath, "test.jsonl")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected no test.jsonl when testPct=0, err=%v", err)
	}

	// 同 seed 必须完全可复现
	rec2, err := svc.ImportSingleFile("数据集B", src, 90, 10, 0, 42, false)
	if err != nil {
		t.Fatalf("ImportSingleFile 2 failed: %v", err)
	}
	if rec1.ID == rec2.ID || rec1.DirPath == rec2.DirPath {
		t.Fatalf("expected distinct immutable dataset dirs")
	}
	if sha256File(t, filepath.Join(rec1.DirPath, "train.jsonl")) != sha256File(t, filepath.Join(rec2.DirPath, "train.jsonl")) {
		t.Fatalf("expected identical train.jsonl for same seed")
	}
	if sha256File(t, filepath.Join(rec1.DirPath, "valid.jsonl")) != sha256File(t, filepath.Join(rec2.DirPath, "valid.jsonl")) {
		t.Fatalf("expected identical valid.jsonl for same seed")
	}

	// 不同 seed 产生不同切分
	rec3, err := svc.ImportSingleFile("数据集C", src, 90, 10, 0, 99, false)
	if err != nil {
		t.Fatalf("ImportSingleFile 3 failed: %v", err)
	}
	if sha256File(t, filepath.Join(rec1.DirPath, "train.jsonl")) == sha256File(t, filepath.Join(rec3.DirPath, "train.jsonl")) {
		t.Fatalf("expected different train.jsonl for different seed")
	}

	// testPct > 0 应生成 test.jsonl
	rec4, err := svc.ImportSingleFile("数据集D", src, 80, 10, 10, 7, false)
	if err != nil {
		t.Fatalf("ImportSingleFile 4 failed: %v", err)
	}
	if rec4.TrainCount != 16 || rec4.ValidCount != 2 || rec4.TestCount != 2 {
		t.Fatalf("expected 16/2/2 split, got %d/%d/%d", rec4.TrainCount, rec4.ValidCount, rec4.TestCount)
	}
	if got := countNonBlankLines(t, filepath.Join(rec4.DirPath, "test.jsonl")); got != 2 {
		t.Fatalf("expected 2 lines in test.jsonl, got %d", got)
	}

	// 脏文件：skipInvalid=false 拒绝，skipInvalid=true 跳过坏行
	dirty := filepath.Join(t.TempDir(), "dirty.jsonl")
	raw := "\xEF\xBB\xBF" +
		`{"text":"ok1"}` + "\r\n" +
		`{bad json` + "\r\n" +
		"\r\n" +
		`{"text":"ok2"}` + "\r\n"
	if err := os.WriteFile(dirty, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ImportSingleFile("脏数据", dirty, 50, 50, 0, 1, false); err == nil {
		t.Fatalf("expected error when skipInvalid=false")
	} else {
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) || appErr.Code != errorsx.CodeJSONLFormat {
			t.Fatalf("expected errorsx.AppError(%s), got %T %v", errorsx.CodeJSONLFormat, err, err)
		}
	}
	cleanRec, err := svc.ImportSingleFile("清洗后", dirty, 50, 50, 0, 1, true)
	if err != nil {
		t.Fatalf("expected skipInvalid=true to succeed: %v", err)
	}
	if cleanRec.TrainCount+cleanRec.ValidCount != 2 || cleanRec.FormatType != FormatText {
		t.Fatalf("unexpected clean record: %+v", cleanRec)
	}
}

func TestImportDirectory_AndExportCleanCopy(t *testing.T) {
	svc, _, _ := newTestService(t)

	badDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(badDir, "train.jsonl"), []byte(`{"text":"a"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ImportDirectory("缺少验证集", badDir); err == nil {
		t.Fatalf("expected error when valid.jsonl is missing")
	}

	emptyValidDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(emptyValidDir, "train.jsonl"), []byte(`{"text":"a"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(emptyValidDir, "valid.jsonl"), []byte("   \n\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ImportDirectory("空验证集", emptyValidDir); err == nil {
		t.Fatalf("expected error when valid.jsonl is empty")
	} else if !strings.Contains(err.Error(), "valid.jsonl 不能为空") {
		t.Fatalf("expected Chinese empty valid.jsonl error, got %q", err.Error())
	}

	goodDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(goodDir, "train.jsonl"), []byte("\xEF\xBB\xBF"+`{"text":"t1"}`+"\r\n"+`{"text":"t2"}`+"\r\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(goodDir, "valid.jsonl"), []byte(`{"text":"v1"}`+"\r\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(goodDir, "test.jsonl"), []byte(`{"text":"x1"}`+"\r\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rec, err := svc.ImportDirectory("目录数据集", goodDir)
	if err != nil {
		t.Fatalf("ImportDirectory failed: %v", err)
	}
	if rec.TrainCount != 2 || rec.ValidCount != 1 || rec.TestCount != 1 || rec.FormatType != FormatText {
		t.Fatalf("unexpected imported dir record: %+v", rec)
	}
	if rec.DirPath == goodDir {
		t.Fatalf("expected ImportDirectory to copy into managed immutable dir")
	}

	// ExportCleanCopy
	dirtySrc := filepath.Join(t.TempDir(), "raw.jsonl")
	cleanDest := filepath.Join(t.TempDir(), "sub", "clean.jsonl")
	raw := "\xEF\xBB\xBF" +
		`{"messages":[{"role":"user","content":"1"}]}` + "\r\n" +
		"\r\n" +
		`{"messages":[{"role":"user","content":123}]}` + "\r\n" +
		`{"messages":[{"role":"user","content":"2"}]}` + "\r\n"
	if err := os.WriteFile(dirtySrc, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	kept, dropped, err := svc.ExportCleanCopy(dirtySrc, cleanDest)
	if err != nil {
		t.Fatalf("ExportCleanCopy failed: %v", err)
	}
	if kept != 2 || dropped != 1 {
		t.Fatalf("expected kept=2 dropped=1, got kept=%d dropped=%d", kept, dropped)
	}
	outBytes, err := os.ReadFile(cleanDest)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.HasPrefix(outBytes, []byte("\xEF\xBB\xBF")) || bytes.Contains(outBytes, []byte("\r")) {
		t.Fatalf("expected clean UTF-8 LF output without BOM/CR, got %q", string(outBytes))
	}
	if countNonBlankLines(t, cleanDest) != 2 {
		t.Fatalf("expected 2 lines in clean copy, got %q", string(outBytes))
	}
}

func TestAppendPendingMessage_AndMergePendingAsNewVersion(t *testing.T) {
	svc, _, _ := newTestService(t)

	// text 数据集必须拒绝回流
	txtSrc := filepath.Join(t.TempDir(), "text.jsonl")
	if err := os.WriteFile(txtSrc, []byte(`{"text":"hello"}`+"\n"+`{"text":"world"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	txtRec, err := svc.ImportSingleFile("纯文本数据集", txtSrc, 50, 50, 0, 1, false)
	if err != nil {
		t.Fatal(err)
	}
	err = svc.AppendPendingMessage(txtRec.ID, []ChatTurn{{Role: "user", Content: "hi"}})
	if err == nil {
		t.Fatalf("expected AppendPendingMessage to reject text dataset")
	}
	if !strings.Contains(err.Error(), "messages") {
		t.Fatalf("expected Chinese error mentioning messages format, got %q", err.Error())
	}

	// messages 数据集：回流绝不修改原 train.jsonl / valid.jsonl
	msgSrc := filepath.Join(t.TempDir(), "msg.jsonl")
	writeMessagesJSONL(t, msgSrc, 10)
	orig, err := svc.ImportSingleFile("对话 v1", msgSrc, 80, 20, 0, 42, false)
	if err != nil {
		t.Fatal(err)
	}
	trainPath := filepath.Join(orig.DirPath, "train.jsonl")
	validPath := filepath.Join(orig.DirPath, "valid.jsonl")
	trainHashBefore := sha256File(t, trainPath)
	validHashBefore := sha256File(t, validPath)

	turn1 := []ChatTurn{{Role: "user", Content: "新问题 1"}, {Role: "assistant", Content: "新回答 1"}}
	turn2 := []ChatTurn{{Role: "user", Content: "新问题 2"}, {Role: "assistant", Content: "新回答 2"}}
	if err := svc.AppendPendingMessage(orig.ID, turn1); err != nil {
		t.Fatalf("AppendPendingMessage 1 failed: %v", err)
	}
	if err := svc.AppendPendingMessage(orig.ID, turn2); err != nil {
		t.Fatalf("AppendPendingMessage 2 failed: %v", err)
	}

	if sha256File(t, trainPath) != trainHashBefore {
		t.Fatalf("train.jsonl was mutated by AppendPendingMessage!")
	}
	if sha256File(t, validPath) != validHashBefore {
		t.Fatalf("valid.jsonl was mutated by AppendPendingMessage!")
	}
	if countNonBlankLines(t, filepath.Join(orig.DirPath, "pending.jsonl")) != 2 {
		t.Fatalf("expected 2 lines in pending.jsonl")
	}

	listAfterAppend, err := svc.List()
	if err != nil {
		t.Fatal(err)
	}
	var foundOrig DatasetRecord
	for _, r := range listAfterAppend {
		if r.ID == orig.ID {
			foundOrig = r
		}
	}
	if foundOrig.PendingCount != 2 {
		t.Fatalf("expected pending_count=2, got %d", foundOrig.PendingCount)
	}

	// 合并生成不可变新版本
	merged, err := svc.MergePendingAsNewVersion(orig.ID, "对话 v2", 80, 20, 0, 123)
	if err != nil {
		t.Fatalf("MergePendingAsNewVersion failed: %v", err)
	}
	if merged.ID == orig.ID || merged.DirPath == orig.DirPath {
		t.Fatalf("expected new ID and new immutable DirPath")
	}
	if merged.ParentDatasetID != orig.ID {
		t.Fatalf("expected parent_dataset_id=%s, got %s", orig.ID, merged.ParentDatasetID)
	}
	origTotal := orig.TrainCount + orig.ValidCount + orig.TestCount
	mergedTotal := merged.TrainCount + merged.ValidCount + merged.TestCount
	if mergedTotal != origTotal+2 {
		t.Fatalf("expected merged total=%d, got %d", origTotal+2, mergedTotal)
	}
	if merged.PendingCount != 0 {
		t.Fatalf("expected merged pending_count=0, got %d", merged.PendingCount)
	}

	// 旧数据集 train/valid 仍未改动，pending_count 归零，pending.jsonl 清空
	if sha256File(t, trainPath) != trainHashBefore {
		t.Fatalf("orig train.jsonl changed after merge!")
	}
	if sha256File(t, validPath) != validHashBefore {
		t.Fatalf("orig valid.jsonl changed after merge!")
	}
	pendingBytes, err := os.ReadFile(filepath.Join(orig.DirPath, "pending.jsonl"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("read pending.jsonl after merge: %v", err)
	}
	if len(bytes.TrimSpace(pendingBytes)) != 0 {
		t.Fatalf("expected orig pending.jsonl cleared after merge, got %q", string(pendingBytes))
	}

	listAfterMerge, err := svc.List()
	if err != nil {
		t.Fatal(err)
	}
	foundOrig = DatasetRecord{}
	for _, r := range listAfterMerge {
		if r.ID == orig.ID {
			foundOrig = r
		}
	}
	if foundOrig.PendingCount != 0 {
		t.Fatalf("expected orig pending_count=0 after merge, got %d", foundOrig.PendingCount)
	}

	// 再次合并无 pending 应返回错误
	if _, err := svc.MergePendingAsNewVersion(orig.ID, "对话 v3", 80, 20, 0, 123); err == nil {
		t.Fatalf("expected error merging empty pending")
	}
}

func TestCreateMessagesDataset_ListAndDelete(t *testing.T) {
	svc, _, _ := newTestService(t)

	convs := [][]ChatTurn{
		{{Role: "user", Content: "q1"}, {Role: "assistant", Content: "a1"}},
		{{Role: "user", Content: "q2"}, {Role: "assistant", Content: "a2"}},
	}
	rec, err := svc.CreateMessagesDataset("快捷回流集", convs)
	if err != nil {
		t.Fatalf("CreateMessagesDataset failed: %v", err)
	}
	if rec.FormatType != FormatMessages || rec.TrainCount+rec.ValidCount+rec.TestCount != 2 {
		t.Fatalf("unexpected created record: %+v", rec)
	}

	if err := svc.AppendPendingMessage(rec.ID, []ChatTurn{{Role: "user", Content: "q3"}}); err != nil {
		t.Fatal(err)
	}
	child, err := svc.MergePendingAsNewVersion(rec.ID, "快捷回流集 v2", 100, 0, 0, 1)
	if err != nil {
		t.Fatal(err)
	}

	// 删除父版本并删除文件：子版本应保留且 parent_dataset_id 置空
	if err := svc.Delete(rec.ID, true); err != nil {
		t.Fatalf("Delete parent failed: %v", err)
	}
	if _, err := os.Stat(rec.DirPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected parent dir deleted, err=%v", err)
	}

	records, err := svc.List()
	if err != nil {
		t.Fatal(err)
	}
	if len(records) != 1 || records[0].ID != child.ID {
		t.Fatalf("expected only child left, got %+v", records)
	}
	if records[0].ParentDatasetID != "" {
		t.Fatalf("expected child parent_dataset_id cleared on parent delete, got %q", records[0].ParentDatasetID)
	}

	// 删除子版本但保留文件
	if err := svc.Delete(child.ID, false); err != nil {
		t.Fatalf("Delete child keep files failed: %v", err)
	}
	if _, err := os.Stat(child.DirPath); err != nil {
		t.Fatalf("expected child dir kept when deleteFiles=false, err=%v", err)
	}
}

func TestTokenStatsAndPreviewChatTemplate(t *testing.T) {
	svc, paths, _ := newTestService(t)

	// 放置假 python 可执行脚本，验证参数传递、HF_ENDPOINT 环境变量、stderr 噪音忽略与结果落库
	pyDir := filepath.Dir(filepath.Join(paths.MLXVenvDir, "bin", "python"))
	if err := os.MkdirAll(pyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakePy := filepath.Join(pyDir, "python")
	script := `#!/usr/bin/env python3
import json, os, sys
sub = sys.argv[2]
print("noisy warning on stderr", file=sys.stderr)
if sub == "stats":
    assert sys.argv[3] == "--model" and sys.argv[4] == "/models/qwen"
    assert sys.argv[5] == "--data-file" and os.path.isfile(sys.argv[6])
    assert sys.argv[7] == "--max-seq" and sys.argv[8] == "1024"
    assert os.environ.get("HF_ENDPOINT")
    print(json.dumps({
        "count": 10,
        "min": 8,
        "p50": 64,
        "p95": 512,
        "max": 1200,
        "mean": 128.5,
        "max_seq": 1024,
        "over_limit_count": 1,
        "over_limit_ratio": 0.1
    }))
elif sub == "preview":
    assert sys.argv[3] == "--model" and sys.argv[4] == "/models/qwen"
    assert sys.argv[5] == "--data-file" and os.path.isfile(sys.argv[6])
    assert sys.argv[7] == "--limit" and sys.argv[8] == "3"
    print(json.dumps({
        "items": [
            {"index": 0, "line": 1, "format_type": "messages", "rendered": "<|im_start|>user\nhi", "token_count": 5, "used_fallback": False}
        ]
    }))
else:
    print(json.dumps({"error": "invalid json at line 2"}))
    sys.exit(1)
`
	if err := os.WriteFile(fakePy, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	convs := [][]ChatTurn{
		{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello"}},
	}
	rec, err := svc.CreateMessagesDataset("统计测试集", convs)
	if err != nil {
		t.Fatal(err)
	}

	stats, err := svc.TokenStats(context.Background(), rec.ID, "/models/qwen", 1024)
	if err != nil {
		t.Fatalf("TokenStats failed: %v", err)
	}
	if stats.Count != 10 || stats.P50 != 64 || stats.P95 != 512 || stats.Max != 1200 || stats.OverLimitCount != 1 {
		t.Fatalf("unexpected TokenStats: %+v", stats)
	}

	// 验证 token_stats_json 已持久化到数据库
	records, err := svc.List()
	if err != nil {
		t.Fatal(err)
	}
	var saved TokenStats
	if err := json.Unmarshal([]byte(records[0].TokenStatsJSON), &saved); err != nil {
		t.Fatalf("expected valid token_stats_json in db, got %q: %v", records[0].TokenStatsJSON, err)
	}
	if saved.P95 != 512 {
		t.Fatalf("expected persisted p95=512, got %+v", saved)
	}

	previews, err := svc.PreviewChatTemplate(context.Background(), rec.ID, "/models/qwen", 3)
	if err != nil {
		t.Fatalf("PreviewChatTemplate failed: %v", err)
	}
	if len(previews) != 1 || previews[0].TokenCount != 5 || !strings.Contains(previews[0].Rendered, "<|im_start|>") {
		t.Fatalf("unexpected previews: %+v", previews)
	}

	// 验证 python 返回 JSON error 时经 errorsx.Translate 翻译为中文 AppError
	errScript := `#!/usr/bin/env python3
import json, sys
print(json.dumps({"error": "JSONDecodeError at line 3: invalid json"}))
sys.exit(1)
`
	if err := os.WriteFile(fakePy, []byte(errScript), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.TokenStats(context.Background(), rec.ID, "/models/qwen", 1024); err == nil {
		t.Fatalf("expected error from helper JSON error")
	} else {
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) || appErr.Code != errorsx.CodeJSONLFormat || !strings.Contains(appErr.UserMessage, "第 3 行") {
			t.Fatalf("expected translated JSONL AppError for line 3, got %T %+v", err, err)
		}
	}

	// 验证缺少 transformers 时的中文错误不会被覆盖为 generic 未识别错误
	missingScript := `#!/usr/bin/env python3
import json, sys
print(json.dumps({"error": "未安装 transformers：请先在「环境设置」中安装或修复 MLX 运行环境。"}, ensure_ascii=False))
sys.exit(1)
`
	if err := os.WriteFile(fakePy, []byte(missingScript), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		call func() error
	}{
		{
			name: "TokenStats",
			call: func() error {
				_, err := svc.TokenStats(context.Background(), rec.ID, "/models/qwen", 1024)
				return err
			},
		},
		{
			name: "PreviewChatTemplate",
			call: func() error {
				_, err := svc.PreviewChatTemplate(context.Background(), rec.ID, "/models/qwen", 3)
				return err
			},
		},
	} {
		err := tc.call()
		if err == nil {
			t.Fatalf("%s: expected missing transformers error", tc.name)
		}
		var appErr errorsx.AppError
		if !errors.As(err, &appErr) {
			t.Fatalf("%s: expected errorsx.AppError, got %T %v", tc.name, err, err)
		}
		if appErr.Code != errorsx.CodeMissingDependency {
			t.Fatalf("%s: expected code %s, got %s (%+v)", tc.name, errorsx.CodeMissingDependency, appErr.Code, appErr)
		}
		if !strings.Contains(appErr.UserMessage, "transformers") || !strings.Contains(appErr.UserMessage, "环境设置") {
			t.Fatalf("%s: expected transformers & 环境设置 in UserMessage, got %q", tc.name, appErr.UserMessage)
		}
		if strings.Contains(appErr.UserMessage, "未识别") {
			t.Fatalf("%s: must not fall back to generic 未识别 error, got %q", tc.name, appErr.UserMessage)
		}
	}
}

func TestSplitIndices_ForcesValidWhenPossible(t *testing.T) {
	cases := []struct {
		name     string
		total    int
		trainPct int
		validPct int
		testPct  int
		wantTr   int
		wantVa   int
		wantTe   int
	}{
		{name: "two_samples_90_10_0", total: 2, trainPct: 90, validPct: 10, testPct: 0, wantTr: 1, wantVa: 1, wantTe: 0},
		{name: "three_samples_90_10_0", total: 3, trainPct: 90, validPct: 10, testPct: 0, wantTr: 2, wantVa: 1, wantTe: 0},
		{name: "two_samples_40_10_50", total: 2, trainPct: 40, validPct: 10, testPct: 50, wantTr: 1, wantVa: 1, wantTe: 0},
		{name: "one_sample_90_10_0", total: 1, trainPct: 90, validPct: 10, testPct: 0, wantTr: 1, wantVa: 0, wantTe: 0},
		{name: "two_samples_100_0_0", total: 2, trainPct: 100, validPct: 0, testPct: 0, wantTr: 2, wantVa: 0, wantTe: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tr, va, te, err := SplitIndices(tc.total, tc.trainPct, tc.validPct, tc.testPct, 42)
			if err != nil {
				t.Fatalf("SplitIndices() error = %v", err)
			}
			if len(tr) != tc.wantTr || len(va) != tc.wantVa || len(te) != tc.wantTe {
				t.Fatalf("got %d/%d/%d, want %d/%d/%d", len(tr), len(va), len(te), tc.wantTr, tc.wantVa, tc.wantTe)
			}
		})
	}
}

func TestCreateMessagesDataset_SingleSampleNeedsMoreSamples(t *testing.T) {
	svc, _, _ := newTestService(t)
	convs := [][]ChatTurn{
		{{Role: "user", Content: "唯一问题"}, {Role: "assistant", Content: "唯一回答"}},
	}
	rec, err := svc.CreateMessagesDataset("单样本数据集", convs)
	if err != nil {
		t.Fatalf("CreateMessagesDataset failed: %v", err)
	}
	if rec.Status != datasetStatusNeedsMoreSamples {
		t.Fatalf("Status = %q, want %q", rec.Status, datasetStatusNeedsMoreSamples)
	}
	if rec.TrainCount != 1 || rec.ValidCount != 0 {
		t.Fatalf("expected 1/0 split for single sample, got %d/%d", rec.TrainCount, rec.ValidCount)
	}
}

func TestRenameDataset(t *testing.T) {
	svc, _, _ := newTestService(t)
	convs := [][]ChatTurn{
		{{Role: "user", Content: "q1"}, {Role: "assistant", Content: "a1"}},
		{{Role: "user", Content: "q2"}, {Role: "assistant", Content: "a2"}},
	}
	rec, err := svc.CreateMessagesDataset("train", convs)
	if err != nil {
		t.Fatalf("CreateMessagesDataset failed: %v", err)
	}

	if _, err := svc.Rename(rec.ID, "   "); err == nil {
		t.Fatal("expected error for blank name")
	}
	if _, err := svc.Rename("missing-id", "新名称"); err == nil {
		t.Fatal("expected error for missing dataset id")
	}

	updated, err := svc.Rename(rec.ID, "  客服问答-v1  ")
	if err != nil {
		t.Fatalf("Rename failed: %v", err)
	}
	if updated.Name != "客服问答-v1" {
		t.Fatalf("Name = %q, want %q", updated.Name, "客服问答-v1")
	}
	if updated.DirPath != rec.DirPath {
		t.Fatalf("DirPath changed from %q to %q", rec.DirPath, updated.DirPath)
	}
}

func TestRequireMLXPython_TorchRoutingAndWindowsExe(t *testing.T) {
	svc, _, _ := newTestService(t)
	tmp := t.TempDir()
	winExe := filepath.Join(tmp, "Scripts", "python.exe")
	if err := os.MkdirAll(filepath.Dir(winExe), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(winExe, []byte("fake-win-python"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc.goos = "windows"
	svc.backendFn = func() string { return "torch" }
	svc.runtimePythonFn = func() string { return winExe }

	got, err := svc.requireMLXPython()
	if err != nil {
		t.Fatalf("expected non-0o111 .exe to pass on windows torch backend, got: %v", err)
	}
	if got != winExe {
		t.Fatalf("got %q, want %q", got, winExe)
	}

	svc.runtimePythonFn = func() string { return filepath.Join(tmp, "Scripts", "missing.exe") }
	_, err = svc.requireMLXPython()
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) || appErr.Code != "torch_env_missing" || !strings.Contains(appErr.UserMessage, "PyTorch") {
		t.Fatalf("expected torch_env_missing AppError, got %#v (err=%v)", appErr, err)
	}

	svc.goos = "darwin"
	svc.backendFn = func() string { return "mlx" }
	svc.runtimePythonFn = func() string { return filepath.Join(tmp, "bin", "missing") }
	_, err = svc.requireMLXPython()
	if !errors.As(err, &appErr) || appErr.Code != "mlx_env_missing" || !strings.Contains(appErr.UserMessage, "MLX") {
		t.Fatalf("expected mlx_env_missing AppError, got %#v (err=%v)", appErr, err)
	}
}

func TestImportSingleFile_AlpacaConvertsToMessages(t *testing.T) {
	svc, _, _ := newTestService(t)
	src := filepath.Join(t.TempDir(), "alpaca.jsonl")
	raw := strings.Join([]string{
		`{"instruction":"问题一","input":"","output":"<think>推理1</think>\n回答1"}`,
		`{"instruction":"翻译","input":"你好","output":"Hello"}`,
		`{"system":"你是医生","instruction":"头痛怎么办","input":null,"output":"建议休息并就医"}`,
		`{"instruction":"坏行缺输出"}`,
	}, "\n") + "\n"
	if err := os.WriteFile(src, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	rec, err := svc.ImportSingleFile("alpaca-demo", src, 70, 30, 0, 42, true)
	if err != nil {
		t.Fatalf("ImportSingleFile alpaca failed: %v", err)
	}
	if rec.FormatType != FormatMessages {
		t.Fatalf("expected stored FormatType %q, got %q", FormatMessages, rec.FormatType)
	}
	if rec.TrainCount+rec.ValidCount != 3 || rec.TrainCount == 0 || rec.ValidCount == 0 {
		t.Fatalf("expected 3 valid rows split across train/valid, got %d/%d", rec.TrainCount, rec.ValidCount)
	}

	// 读取 train.jsonl + valid.jsonl 并验证每行都是合法 messages 且 <think> 未被转义为 \u003c
	foundThink := false
	foundInputMerged := false
	foundSystem := false
	for _, split := range []string{"train.jsonl", "valid.jsonl"} {
		splitPath := filepath.Join(rec.DirPath, split)
		rep, err := ValidateFile(splitPath)
		if err != nil {
			t.Fatalf("validate %s: %v", split, err)
		}
		if rep.FormatType != FormatMessages || len(rep.Errors) != 0 {
			t.Fatalf("expected clean messages in %s, got %+v", split, rep)
		}
		data, err := os.ReadFile(splitPath)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			if strings.Contains(line, `\u003c`) || strings.Contains(line, `\u003e`) {
				t.Fatalf("expected literal <think> tags without HTML escaping, got %s", line)
			}
			var payload struct {
				Messages []ChatTurn `json:"messages"`
			}
			if err := json.Unmarshal([]byte(line), &payload); err != nil {
				t.Fatalf("unmarshal converted line: %v", err)
			}
			if len(payload.Messages) == 2 && payload.Messages[0].Role == "user" && payload.Messages[0].Content == "问题一" &&
				payload.Messages[1].Role == "assistant" && payload.Messages[1].Content == "<think>推理1</think>\n回答1" {
				foundThink = true
			}
			if len(payload.Messages) == 2 && payload.Messages[0].Content == "翻译\n\n你好" &&
				payload.Messages[1].Content == "Hello" {
				foundInputMerged = true
			}
			if len(payload.Messages) == 3 && payload.Messages[0].Role == "system" && payload.Messages[0].Content == "你是医生" &&
				payload.Messages[1].Role == "user" && payload.Messages[1].Content == "头痛怎么办" &&
				payload.Messages[2].Role == "assistant" && payload.Messages[2].Content == "建议休息并就医" {
				foundSystem = true
			}
		}
	}
	if !foundThink || !foundInputMerged || !foundSystem {
		t.Fatalf("missing converted rows: think=%v inputMerged=%v system=%v", foundThink, foundInputMerged, foundSystem)
	}

	// ExportCleanCopy 保留原有效 Alpaca 行并剔除异常行
	cleanDest := filepath.Join(t.TempDir(), "alpaca-clean.jsonl")
	kept, dropped, err := svc.ExportCleanCopy(src, cleanDest)
	if err != nil {
		t.Fatalf("ExportCleanCopy alpaca failed: %v", err)
	}
	if kept != 3 || dropped != 1 {
		t.Fatalf("expected kept=3 dropped=1, got kept=%d dropped=%d", kept, dropped)
	}
	cleanRep, err := ValidateFile(cleanDest)
	if err != nil {
		t.Fatalf("validate clean copy: %v", err)
	}
	if cleanRep.FormatType != FormatAlpaca || cleanRep.ValidLines != 3 || len(cleanRep.Errors) != 0 {
		t.Fatalf("expected clean alpaca copy, got %+v", cleanRep)
	}
}

func TestImportDirectory_AlpacaConvertsAndRejectsMix(t *testing.T) {
	svc, _, _ := newTestService(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "train.jsonl"), []byte(`{"instruction":"q1","input":"","output":"a1"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "valid.jsonl"), []byte(`{"instruction":"q2","input":"ctx","output":"a2"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	rec, err := svc.ImportDirectory("alpaca-dir", dir)
	if err != nil {
		t.Fatalf("ImportDirectory alpaca failed: %v", err)
	}
	if rec.FormatType != FormatMessages || rec.TrainCount != 1 || rec.ValidCount != 1 {
		t.Fatalf("unexpected imported dir record: %+v", rec)
	}

	// 跨文件混用 alpaca 与 messages 应拒绝
	mixedDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(mixedDir, "train.jsonl"), []byte(`{"instruction":"q1","input":"","output":"a1"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mixedDir, "valid.jsonl"), []byte(`{"messages":[{"role":"user","content":"q2"},{"role":"assistant","content":"a2"}]}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ImportDirectory("mixed-dir", mixedDir); err == nil {
		t.Fatal("expected error when train.jsonl is alpaca and valid.jsonl is messages")
	}
}
