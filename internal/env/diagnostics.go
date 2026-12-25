package env

import (
	"archive/zip"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/db"
)

const (
	redactedHFTokenPlaceholder = "[REDACTED_HF_TOKEN]"
	redactedBearerReplacement  = "Bearer [REDACTED]"
	redactedAPIKeyPlaceholder  = "[REDACTED_API_KEY]"
	diagnosticsDetectTimeout   = 3*probeTimeout + 5*time.Second
)

var (
	reHFTokenAssign = regexp.MustCompile(`(?i)(HF_TOKEN\s*=\s*["']?)([^\s"'\\,;}\]]+)`)
	reAPIKeyAssign  = regexp.MustCompile(`(?i)(api[_-]?key["']?\s*[:=]\s*["']?)([^\s"'\\,;}\]]+)`)
	reBasic         = regexp.MustCompile(`(?i)(Authorization["']?\s*[:=]\s*["']?Basic\s+)([^\s"'\\,;}\]]+)`)
	reBearer        = regexp.MustCompile(`(?i)Bearer\s+[^\s"'\\,;}\]]+`)
	reSKToken       = regexp.MustCompile(`(?i)\bsk-[A-Za-z0-9_-]{16,}`)
	reHFToken       = regexp.MustCompile(`(^|[^A-Za-z0-9_])(hf_[A-Za-z0-9_-]{8,})`)
)

type redactedSettingsPayload struct {
	HFEndpoint          string   `json:"hf_endpoint"`
	PyPIMirror          string   `json:"pypi_mirror"`
	PythonInstallMirror string   `json:"python_install_mirror"`
	ArtifactsRoot       string   `json:"artifacts_root"`
	HFCacheDirs         []string `json:"hf_cache_dirs"`
	CustomLlamaCPPDir   string   `json:"custom_llama_cpp_dir"`
	CustomUVPath        string   `json:"custom_uv_path"`
	DefaultPort         int      `json:"default_port"`
	OnboardingDone      bool     `json:"onboarding_done"`
	HFTokenConfigured   bool     `json:"hf_token_configured"`
	PreferredProvider   string   `json:"preferred_provider"`
	PreferredGPUIndex   int      `json:"preferred_gpu_index"`
	ExperimentalQLoRA   bool     `json:"experimental_qlora"`
	PyTorchIndexURL     string   `json:"pytorch_index_url"`
}

type diagnosticErrorRecord struct {
	Source       string `json:"source"`
	ID           string `json:"id"`
	NameOrKind   string `json:"name_or_kind"`
	Status       string `json:"status"`
	ErrorSummary string `json:"error_summary"`
	Timestamp    int64  `json:"timestamp"`
}

// ExportDiagnosticsZip 将脱敏后的环境快照、设置、失败任务记录与最近任务日志导出为 ZIP 压缩包。
func (s *Service) ExportDiagnosticsZip(destPath string, database *db.DB) error {
	if strings.TrimSpace(destPath) == "" {
		return fmt.Errorf("diagnostics destination path must not be empty")
	}

	var secrets []string
	tokenConfigured := false
	if token, err := s.tokens.GetHFToken(); err == nil && strings.TrimSpace(token) != "" {
		tokenConfigured = true
		secrets = append(secrets, strings.TrimSpace(token))
	}

	envJSON, err := s.buildEnvSnapshotJSON(secrets)
	if err != nil {
		return err
	}
	settingsJSON, err := s.buildRedactedSettingsJSON(tokenConfigured, secrets)
	if err != nil {
		return err
	}
	errorsJSON, err := buildRecentErrorsJSON(database, secrets)
	if err != nil {
		return err
	}
	taskLogsText := s.buildRedactedTaskLogs(secrets)

	return writeZipAtomic(destPath, map[string][]byte{
		"env.json":               envJSON,
		"settings_redacted.json": settingsJSON,
		"recent_errors.json":     errorsJSON,
		"task_logs.txt":          []byte(taskLogsText),
	})
}

func (s *Service) buildEnvSnapshotJSON(secrets []string) ([]byte, error) {
	status := s.cachedStatus()
	if status == nil {
		ctx, cancel := context.WithTimeout(context.Background(), diagnosticsDetectTimeout)
		detected, err := s.Detect(ctx)
		cancel()
		if err != nil {
			fallback := map[string]any{
				"detect_error": redactText(err.Error(), secrets...),
			}
			data, marshalErr := json.MarshalIndent(fallback, "", "  ")
			if marshalErr != nil {
				return nil, fmt.Errorf("marshal fallback env json: %w", marshalErr)
			}
			return append(data, '\n'), nil
		}
		status = &detected
	}

	redacted := redactStatus(*status, secrets...)
	data, err := json.MarshalIndent(redacted, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal env.json: %w", err)
	}
	return append(data, '\n'), nil
}

func (s *Service) buildRedactedSettingsJSON(tokenConfigured bool, secrets []string) ([]byte, error) {
	cfg, err := s.loadSettings()
	if err != nil {
		cfg = config.DefaultSettings(s.paths)
	}
	cacheDirs := make([]string, len(cfg.HFCacheDirs))
	for i, d := range cfg.HFCacheDirs {
		cacheDirs[i] = redactText(d, secrets...)
	}
	payload := redactedSettingsPayload{
		HFEndpoint:          redactText(cfg.HFEndpoint, secrets...),
		PyPIMirror:          redactText(cfg.PyPIMirror, secrets...),
		PythonInstallMirror: redactText(cfg.PythonInstallMirror, secrets...),
		ArtifactsRoot:       redactText(cfg.ArtifactsRoot, secrets...),
		HFCacheDirs:         cacheDirs,
		CustomLlamaCPPDir:   redactText(cfg.CustomLlamaCPPDir, secrets...),
		CustomUVPath:        redactText(cfg.CustomUVPath, secrets...),
		DefaultPort:         cfg.DefaultPort,
		OnboardingDone:      cfg.OnboardingDone,
		HFTokenConfigured:   tokenConfigured,
		PreferredProvider:   redactText(cfg.PreferredProvider, secrets...),
		PreferredGPUIndex:   cfg.PreferredGPUIndex,
		ExperimentalQLoRA:   cfg.ExperimentalQLoRA,
		PyTorchIndexURL:     redactText(cfg.PyTorchIndexURL, secrets...),
	}
	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal settings_redacted.json: %w", err)
	}
	return append(data, '\n'), nil
}

func redactStatus(st Status, secrets ...string) Status {
	st.Arch = redactText(st.Arch, secrets...)
	st.ChipName = redactText(st.ChipName, secrets...)
	st.MemoryTier = redactText(st.MemoryTier, secrets...)
	st.UVPath = redactText(st.UVPath, secrets...)
	st.UVSource = redactText(st.UVSource, secrets...)
	st.MLXLMVersion = redactText(st.MLXLMVersion, secrets...)
	st.MLXVersion = redactText(st.MLXVersion, secrets...)
	st.PythonVersion = redactText(st.PythonVersion, secrets...)
	st.LlamaQuantizePath = redactText(st.LlamaQuantizePath, secrets...)
	st.LlamaServerPath = redactText(st.LlamaServerPath, secrets...)
	st.ConvertScriptPath = redactText(st.ConvertScriptPath, secrets...)
	st.OllamaPath = redactText(st.OllamaPath, secrets...)
	st.Platform = redactText(st.Platform, secrets...)
	st.Backend = redactText(st.Backend, secrets...)
	st.Provider = redactText(st.Provider, secrets...)
	st.InstalledProvider = redactText(st.InstalledProvider, secrets...)
	st.OSVersion = redactText(st.OSVersion, secrets...)
	st.TorchVersion = redactText(st.TorchVersion, secrets...)
	if len(st.GPUCandidates) > 0 {
		gpus := make([]GPUInfo, len(st.GPUCandidates))
		for i, gpu := range st.GPUCandidates {
			gpus[i] = redactGPUInfo(gpu, secrets...)
		}
		st.GPUCandidates = gpus
	}
	if st.SelectedGPU != nil {
		cp := redactGPUInfo(*st.SelectedGPU, secrets...)
		st.SelectedGPU = &cp
	}
	st.Capabilities.Backend = redactText(st.Capabilities.Backend, secrets...)
	st.Capabilities.Provider = redactText(st.Capabilities.Provider, secrets...)
	st.Capabilities.InstallSizeHintGB = redactText(st.Capabilities.InstallSizeHintGB, secrets...)
	if len(st.Capabilities.Warnings) > 0 {
		warns := make([]string, len(st.Capabilities.Warnings))
		for i, w := range st.Capabilities.Warnings {
			warns[i] = redactText(w, secrets...)
		}
		st.Capabilities.Warnings = warns
	}
	return st
}

func redactGPUInfo(g GPUInfo, secrets ...string) GPUInfo {
	g.Name = redactText(g.Name, secrets...)
	g.Vendor = redactText(g.Vendor, secrets...)
	g.DriverVersion = redactText(g.DriverVersion, secrets...)
	g.ArchTag = redactText(g.ArchTag, secrets...)
	g.CUDAVersion = redactText(g.CUDAVersion, secrets...)
	g.RecommendedProvider = redactText(g.RecommendedProvider, secrets...)
	g.ProviderNote = redactText(g.ProviderNote, secrets...)
	return g
}

func buildRecentErrorsJSON(database *db.DB, secrets []string) ([]byte, error) {
	records := make([]diagnosticErrorRecord, 0)
	if database != nil && database.SQL() != nil {
		sqlDB := database.SQL()

		runRows, err := sqlDB.Query(
			`SELECT id, name, status, COALESCE(error_summary, ''), started_at
			 FROM training_runs
			 WHERE status = 'failed' OR (error_summary IS NOT NULL AND error_summary != '')
			 ORDER BY started_at DESC
			 LIMIT 50`,
		)
		if err != nil {
			return nil, fmt.Errorf("query training_runs errors: %w", err)
		}
		for runRows.Next() {
			var rec diagnosticErrorRecord
			rec.Source = "training_runs"
			if err := runRows.Scan(&rec.ID, &rec.NameOrKind, &rec.Status, &rec.ErrorSummary, &rec.Timestamp); err != nil {
				_ = runRows.Close()
				return nil, fmt.Errorf("scan training_runs error row: %w", err)
			}
			rec.ID = redactText(rec.ID, secrets...)
			rec.NameOrKind = redactText(rec.NameOrKind, secrets...)
			rec.Status = redactText(rec.Status, secrets...)
			rec.ErrorSummary = redactText(rec.ErrorSummary, secrets...)
			records = append(records, rec)
		}
		if err := runRows.Err(); err != nil {
			_ = runRows.Close()
			return nil, fmt.Errorf("iterate training_runs error rows: %w", err)
		}
		_ = runRows.Close()

		exportRows, err := sqlDB.Query(
			`SELECT id, kind, status, COALESCE(error_summary, ''), created_at
			 FROM export_jobs
			 WHERE status = 'failed' OR (error_summary IS NOT NULL AND error_summary != '')
			 ORDER BY created_at DESC
			 LIMIT 50`,
		)
		if err != nil {
			return nil, fmt.Errorf("query export_jobs errors: %w", err)
		}
		for exportRows.Next() {
			var rec diagnosticErrorRecord
			rec.Source = "export_jobs"
			if err := exportRows.Scan(&rec.ID, &rec.NameOrKind, &rec.Status, &rec.ErrorSummary, &rec.Timestamp); err != nil {
				_ = exportRows.Close()
				return nil, fmt.Errorf("scan export_jobs error row: %w", err)
			}
			rec.ID = redactText(rec.ID, secrets...)
			rec.NameOrKind = redactText(rec.NameOrKind, secrets...)
			rec.Status = redactText(rec.Status, secrets...)
			rec.ErrorSummary = redactText(rec.ErrorSummary, secrets...)
			records = append(records, rec)
		}
		if err := exportRows.Err(); err != nil {
			_ = exportRows.Close()
			return nil, fmt.Errorf("iterate export_jobs error rows: %w", err)
		}
		_ = exportRows.Close()
	}

	data, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal recent_errors.json: %w", err)
	}
	return append(data, '\n'), nil
}

func (s *Service) buildRedactedTaskLogs(secrets []string) string {
	var b strings.Builder

	if s.tasks != nil {
		seen := make(map[string]struct{})
		taskIDs := s.tasks.RecentTaskIDs(30)
		taskIDs = append(taskIDs, s.snapshotTaskIDs()...)
		for _, id := range taskIDs {
			if _, dup := seen[id]; dup {
				continue
			}
			seen[id] = struct{}{}
			lines := s.tasks.Logs(id)
			if len(lines) == 0 {
				continue
			}
			fmt.Fprintf(&b, "=== task: %s ===\n", id)
			for _, line := range lines {
				ts := time.UnixMilli(line.Timestamp).UTC().Format(time.RFC3339)
				fmt.Fprintf(&b, "%s [%s] %s\n", ts, line.Stream, line.Line)
			}
		}
	} else {
		for _, line := range s.snapshotFallbackLogs() {
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}

	if b.Len() == 0 {
		return "(no task logs recorded)\n"
	}
	return redactText(b.String(), secrets...)
}

func redactText(input string, secrets ...string) string {
	out := input
	for _, secret := range secrets {
		if secret != "" {
			out = strings.ReplaceAll(out, secret, redactedHFTokenPlaceholder)
		}
	}
	out = reHFTokenAssign.ReplaceAllString(out, "${1}"+redactedHFTokenPlaceholder)
	out = reAPIKeyAssign.ReplaceAllString(out, "${1}[REDACTED]")
	out = reBasic.ReplaceAllString(out, "${1}[REDACTED]")
	out = reBearer.ReplaceAllString(out, redactedBearerReplacement)
	out = reSKToken.ReplaceAllString(out, redactedAPIKeyPlaceholder)
	out = reHFToken.ReplaceAllStringFunc(out, func(match string) string {
		parts := reHFToken.FindStringSubmatch(match)
		if len(parts) != 3 {
			return match
		}
		prefix, token := parts[1], parts[2]
		if !isLikelyHFToken(token) {
			return match
		}
		return prefix + redactedHFTokenPlaceholder
	})
	return out
}

func isLikelyHFToken(token string) bool {
	// 长随机值（hf_ + >=24 字符）始终按 token 处理；较短字符串需含大写字母或数字，避免误伤 hf_cache_dirs / hf_hub_download 等常见标识符。
	if len(token) >= len("hf_")+24 {
		return true
	}
	for i := len("hf_"); i < len(token); i++ {
		c := token[i]
		if (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
			return true
		}
	}
	return false
}

func writeZipAtomic(destPath string, files map[string][]byte) error {
	dir := filepath.Dir(destPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create diagnostics dir %q: %w", dir, err)
	}

	tmp, err := os.CreateTemp(dir, "."+filepath.Base(destPath)+".*.tmp")
	if err != nil {
		return fmt.Errorf("create temp diagnostics zip: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	zw := zip.NewWriter(tmp)
	names := []string{"env.json", "settings_redacted.json", "recent_errors.json", "task_logs.txt"}
	for _, name := range names {
		data, ok := files[name]
		if !ok {
			continue
		}
		w, err := zw.Create(name)
		if err != nil {
			_ = zw.Close()
			_ = tmp.Close()
			return fmt.Errorf("create zip entry %q: %w", name, err)
		}
		if _, err := w.Write(data); err != nil {
			_ = zw.Close()
			_ = tmp.Close()
			return fmt.Errorf("write zip entry %q: %w", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("finalize zip: %w", err)
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("chmod diagnostics zip: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close diagnostics zip: %w", err)
	}
	if err := os.Rename(tmpPath, destPath); err != nil {
		return fmt.Errorf("rename diagnostics zip to %q: %w", destPath, err)
	}
	cleanup = false
	return nil
}
