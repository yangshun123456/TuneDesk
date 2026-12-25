package env

import (
	"archive/zip"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

func TestExportDiagnosticsZipRedactsSecrets(t *testing.T) {
	const (
		secretToken   = "hf_secret_token_123"
		otherHFToken  = "hf_other_leaked_99999"
		bearerSecret  = "eyJhbGciOiJIUzI1NiJ9.supersecret"
	)

	home := t.TempDir()
	paths := config.PathsForHome(home)
	if err := config.EnsureDirs(paths); err != nil {
		t.Fatal(err)
	}

	database, err := db.Open(paths.DBPath)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = database.Close() }()

	_, err = database.SQL().Exec(
		`INSERT INTO training_runs (id, name, adapter_dir, config_yaml, mode, status, started_at, finished_at, error_summary)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		"run-fail-1",
		"lora-test",
		"/tmp/adapter",
		"iters: 100",
		"lora",
		"failed",
		1700000000,
		1700000100,
		"401 Unauthorized using "+secretToken+" and Authorization: Bearer "+bearerSecret,
	)
	if err != nil {
		t.Fatal(err)
	}

	_, err = database.SQL().Exec(
		`INSERT INTO export_jobs (id, kind, target_format, output_path, status, error_summary, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?)`,
		"exp-fail-1",
		"export_gguf",
		"q4_k_m",
		"/tmp/out.gguf",
		"failed",
		"failed with token "+otherHFToken,
		1700000200,
	)
	if err != nil {
		t.Fatal(err)
	}

	store := config.NewStore(paths)
	fakeUV := filepath.Join(t.TempDir(), "uv")
	if err := os.WriteFile(fakeUV, []byte("#!/bin/sh\necho 'auth error with "+secretToken+" Bearer "+bearerSecret+"' >&2\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := config.DefaultSettings(paths)
	cfg.CustomUVPath = fakeUV
	cfg.HFEndpoint = "https://hf-mirror.com?token=" + secretToken
	if err := store.Save(cfg); err != nil {
		t.Fatal(err)
	}

	tokens := config.NewTokenStoreWithBackend(filepath.Join(paths.AppSupportDir, "hf_token.json"), nil)
	if err := tokens.SetHFToken(secretToken); err != nil {
		t.Fatal(err)
	}

	mgr := task.NewManager(nil)
	svc := NewService(paths, store, tokens, mgr)
	svc.exePathFn = func() (string, error) { return "", errors.New("no exe") }
	svc.readSysmonFn = func(string) (sysmon.Snapshot, error) {
		return sysmon.Snapshot{
			Arch:          "arm64",
			ChipName:      "Apple M3",
			TotalMemBytes: 16 * 1024 * 1024 * 1024,
			FreeDiskBytes: 80 * 1024 * 1024 * 1024,
		}, nil
	}
	svc.lookPathFn = func(string) (string, error) { return "", errors.New("not found") }
	svc.brewPrefixes = []string{t.TempDir()}

	// Trigger a failing env install so task_logs.txt contains a real captured log line with the secret.
	_ = svc.EnsureMLXVenv(context.Background(), "tsinghua", false, nil)

	// Record a finished failed heavy task to confirm its logs are included and redacted.
	finishedID, err := mgr.AcquireHeavy(task.KindExportGGUF, "export-finished-fail", nil)
	if err != nil {
		t.Fatal(err)
	}
	mgr.AppendLog(finishedID, "stderr", "finished export failed with "+otherHFToken)
	mgr.ReleaseHeavy(finishedID)

	// Also populate an active task with a secret log line.
	activeID, err := mgr.AcquireHeavy(task.KindTrain, "train-secret", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer mgr.ReleaseHeavy(activeID)
	mgr.AppendLog(activeID, "stderr", "active task leaked "+otherHFToken)

	dest := filepath.Join(t.TempDir(), "diagnostics.zip")
	if err := svc.ExportDiagnosticsZip(dest, database); err != nil {
		t.Fatalf("ExportDiagnosticsZip failed: %v", err)
	}

	zr, err := zip.OpenReader(dest)
	if err != nil {
		t.Fatalf("open diagnostics zip: %v", err)
	}
	defer func() { _ = zr.Close() }()

	files := make(map[string]string, len(zr.File))
	for _, f := range zr.File {
		rc, err := f.Open()
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			t.Fatal(err)
		}
		files[f.Name] = string(data)
	}

	required := []string{"env.json", "settings_redacted.json", "recent_errors.json", "task_logs.txt"}
	for _, name := range required {
		content, ok := files[name]
		if !ok {
			t.Fatalf("missing required zip entry %q (got %v)", name, keys(files))
		}
		for _, secret := range []string{secretToken, otherHFToken, bearerSecret} {
			if strings.Contains(content, secret) {
				t.Fatalf("entry %q leaked secret %q: %s", name, secret, content)
			}
		}
	}

	var envObj Status
	if err := json.Unmarshal([]byte(files["env.json"]), &envObj); err != nil {
		t.Fatalf("env.json invalid JSON: %v", err)
	}
	if envObj.MemoryTier != "16gb" {
		t.Fatalf("env.json MemoryTier = %q, want 16gb", envObj.MemoryTier)
	}

	var settingsObj map[string]any
	if err := json.Unmarshal([]byte(files["settings_redacted.json"]), &settingsObj); err != nil {
		t.Fatalf("settings_redacted.json invalid JSON: %v", err)
	}
	if settingsObj["hf_token_configured"] != true {
		t.Fatalf("expected hf_token_configured=true, got %+v", settingsObj)
	}
	if ep, ok := settingsObj["hf_endpoint"].(string); !ok || !strings.Contains(ep, "[REDACTED_HF_TOKEN]") {
		t.Fatalf("expected redacted hf_endpoint, got %+v", settingsObj["hf_endpoint"])
	}

	var errorsList []map[string]any
	if err := json.Unmarshal([]byte(files["recent_errors.json"]), &errorsList); err != nil {
		t.Fatalf("recent_errors.json invalid JSON: %v", err)
	}
	if len(errorsList) != 2 {
		t.Fatalf("expected 2 recent errors, got %d: %s", len(errorsList), files["recent_errors.json"])
	}
	if !strings.Contains(files["recent_errors.json"], "Bearer [REDACTED]") {
		t.Fatalf("expected Bearer redaction in recent_errors.json, got: %s", files["recent_errors.json"])
	}

	if !strings.Contains(files["task_logs.txt"], "[REDACTED_HF_TOKEN]") {
		t.Fatalf("expected redacted placeholder in task_logs.txt, got: %s", files["task_logs.txt"])
	}
	if !strings.Contains(files["task_logs.txt"], "active task leaked") {
		t.Fatalf("expected active task log in task_logs.txt, got: %s", files["task_logs.txt"])
	}
	if !strings.Contains(files["task_logs.txt"], "finished export failed with [REDACTED_HF_TOKEN]") {
		t.Fatalf("expected finished failed task log redacted in task_logs.txt, got: %s", files["task_logs.txt"])
	}
}

func TestRedactTextSecretsAndIdentifiers(t *testing.T) {
	input := strings.Join([]string{
		"HF_TOKEN=abc123SECRETtoken",
		`api_key=xyz987654secret`,
		`"api_key": "quoted_secret_value"`,
		"Authorization: Basic dXNlcjpwYXNzd29yZA==",
		"Authorization: Bearer bearer_token_xyz",
		"key=sk-proj1234567890abcdef",
		"raw_hf=hf_other_leaked_99999",
		"long_lower=hf_abcdefghijklmnopqrstuvwxyz",
		"ids: hf_cache_dirs hf_hub_download hf_transfer hf_endpoint hf_token_configured my_hf_models_dir",
	}, "\n")

	got := redactText(input)

	mustNotContain := []string{
		"abc123SECRETtoken",
		"xyz987654secret",
		"quoted_secret_value",
		"dXNlcjpwYXNzd29yZA==",
		"bearer_token_xyz",
		"sk-proj1234567890abcdef",
		"hf_other_leaked_99999",
		"hf_abcdefghijklmnopqrstuvwxyz",
	}
	for _, secret := range mustNotContain {
		if strings.Contains(got, secret) {
			t.Fatalf("redactText leaked %q in output:\n%s", secret, got)
		}
	}

	mustPreserve := []string{
		"hf_cache_dirs",
		"hf_hub_download",
		"hf_transfer",
		"hf_endpoint",
		"hf_token_configured",
		"my_hf_models_dir",
	}
	for _, ident := range mustPreserve {
		if !strings.Contains(got, ident) {
			t.Fatalf("redactText corrupted identifier %q in output:\n%s", ident, got)
		}
	}

	if diagnosticsDetectTimeout != 3*probeTimeout+5*1e9 {
		t.Fatalf("unexpected diagnosticsDetectTimeout: %v", diagnosticsDetectTimeout)
	}
}

func keys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
