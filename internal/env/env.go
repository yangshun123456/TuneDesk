package env

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"mlx-workbench/internal/config"
	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

const (
	// MemoryTier8GB 表示统一内存 <= 10 GiB。
	MemoryTier8GB = "8gb"
	// MemoryTier16GB 表示统一内存 (10, 20] GiB。
	MemoryTier16GB = "16gb"
	// MemoryTier24GB 表示统一内存 (20, 28] GiB。
	MemoryTier24GB = "24gb"
	// MemoryTier32GBPlus 表示统一内存 > 28 GiB。
	MemoryTier32GBPlus = "32gb+"

	// UVSourceBundled 表示来自 .app/Contents/Resources/bin/uv 的内置 uv。
	UVSourceBundled = "bundled"
	// UVSourceCustom 表示来自用户设置的自定义 uv 路径。
	UVSourceCustom = "custom"
	// UVSourceSystem 表示来自系统 PATH 的 uv。
	UVSourceSystem = "system"
	// UVSourceMissing 表示未找到可用的 uv。
	UVSourceMissing = "missing"

	// DefaultKBEmbedModel 为知识库默认本地 CPU 语义向量模型。
	DefaultKBEmbedModel = "BAAI/bge-small-zh-v1.5"

	gibBytes        = 1024.0 * 1024.0 * 1024.0
	probeTimeout    = 15 * time.Second
	maxTrackedTasks = 50
	maxFallbackLogs = 2000

	ggufProbeScript = `import importlib.metadata as m, sys
required = ("gguf", "torch", "sentencepiece", "transformers", "protobuf", "numpy")
missing = []
for pkg in required:
    try:
        m.version(pkg)
    except m.PackageNotFoundError:
        missing.append(pkg)
sys.exit(1 if missing else 0)
`
)

// Status 描述硬件架构、统一内存、磁盘空间、uv 来源及双虚拟环境/导出工具就绪状态。
type Status struct {
	ArchSupported     bool    `json:"arch_supported"`
	Arch              string  `json:"arch"`
	ChipName          string  `json:"chip_name"`
	TotalMemGB        float64 `json:"total_mem_gb"`
	FreeDiskGB        float64 `json:"free_disk_gb"`
	MemoryTier        string  `json:"memory_tier"`
	UVPath            string  `json:"uv_path"`
	UVSource          string  `json:"uv_source"`
	MLXVenvReady      bool    `json:"mlx_venv_ready"`
	MLXLMVersion      string  `json:"mlx_lm_version"`
	MLXVersion        string  `json:"mlx_version"`
	PythonVersion     string  `json:"python_version"`
	LlamaQuantizePath string  `json:"llama_quantize_path"`
	ConvertScriptPath string  `json:"convert_script_path"`
	GGUFVenvReady     bool    `json:"gguf_venv_ready"`
	KBVenvReady       bool    `json:"kb_venv_ready"`
	KBModelReady      bool    `json:"kb_model_ready"`
	KBModelName       string  `json:"kb_model_name"`
	KBPackages        string  `json:"kb_packages"`
	OllamaPath        string  `json:"ollama_path"`
}

// Service 提供环境自检、独立双 venv 安装、HF 环境变量构建及诊断包导出能力。
type Service struct {
	paths    config.Paths
	settings *config.Store
	tokens   config.TokenStore
	tasks    *task.Manager

	// 测试注入钩子，默认使用真实系统实现。
	exePathFn    func() (string, error)
	readSysmonFn func(diskPath string) (sysmon.Snapshot, error)
	lookPathFn   func(file string) (string, error)
	brewPrefixes []string
	runProcessFn func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error

	mlxInstallMu  sync.Mutex
	ggufInstallMu sync.Mutex
	kbInstallMu   sync.Mutex

	lastStatusMu sync.RWMutex
	lastStatus   *Status

	logsMu        sync.Mutex
	recentTaskIDs []string
	fallbackLogs  []string
}

type runtimeProbePayload struct {
	PythonVersion       string `json:"python_version"`
	Arch                string `json:"arch"`
	MLXVersion          string `json:"mlx_version"`
	MLXLMVersion        string `json:"mlx_lm_version"`
	HFHubVersion        string `json:"hf_hub_version"`
	TransformersVersion string `json:"transformers_version"`
}

type kbProbePayload struct {
	FastEmbed  bool `json:"fastembed"`
	PyPDF      bool `json:"pypdf"`
	Docx       bool `json:"docx"`
	ModelReady bool `json:"model_ready"`
}

// NewService 创建环境检测与运行时管理服务实例。
func NewService(paths config.Paths, settings *config.Store, tokens config.TokenStore, tasks *task.Manager) *Service {
	return &Service{
		paths:        paths,
		settings:     settings,
		tokens:       tokens,
		tasks:        tasks,
		exePathFn:    os.Executable,
		readSysmonFn: sysmon.Read,
		lookPathFn:   exec.LookPath,
		brewPrefixes: append([]string(nil), defaultBrewPrefixes...),
		runProcessFn: task.RunProcess,
	}
}

// ClassifyMemoryTier 根据统一内存大小（GiB）划分推荐档位。
func ClassifyMemoryTier(totalMemGB float64) string {
	switch {
	case totalMemGB <= 10:
		return MemoryTier8GB
	case totalMemGB <= 20:
		return MemoryTier16GB
	case totalMemGB <= 28:
		return MemoryTier24GB
	default:
		return MemoryTier32GBPlus
	}
}

// MLXPythonPath 返回独立 MLX 虚拟环境内的 Python 可执行文件路径。
func (s *Service) MLXPythonPath() string {
	return filepath.Join(s.paths.MLXVenvDir, "bin", "python")
}

// GGUFPythonPath 返回独立 GGUF 转换虚拟环境内的 Python 可执行文件路径。
func (s *Service) GGUFPythonPath() string {
	return filepath.Join(s.paths.GGUFVenvDir, "bin", "python")
}

// KBPythonPath 返回独立知识库轻量虚拟环境内的 Python 可执行文件路径。
func (s *Service) KBPythonPath() string {
	return filepath.Join(s.paths.KBVenvDir, "bin", "python")
}

// KBModelsDir 返回知识库本地向量模型缓存目录路径。
func (s *Service) KBModelsDir() string {
	return s.paths.KBModelsDir
}

// HFEnv 返回注入了 HF_ENDPOINT、HF_HUB_DISABLE_TELEMETRY=1 及可选 HF_TOKEN 的子进程环境变量列表。
func (s *Service) HFEnv() ([]string, error) {
	cfg, err := s.loadSettings()
	if err != nil {
		return nil, err
	}
	token, err := s.tokens.GetHFToken()
	if err != nil {
		return nil, err
	}

	updates := map[string]string{
		"HF_ENDPOINT":              cfg.HFEndpoint,
		"HF_HUB_DISABLE_TELEMETRY": "1",
		"NO_COLOR":                 "1",
	}
	if strings.TrimSpace(token) != "" {
		updates["HF_TOKEN"] = strings.TrimSpace(token)
	}
	return upsertEnv(os.Environ(), updates), nil
}

// Detect 采集硬件资源、uv 来源、llama.cpp/ollama 及双虚拟环境就绪状态。
func (s *Service) Detect(ctx context.Context) (Status, error) {
	if err := ctx.Err(); err != nil {
		return Status{}, err
	}

	cfg, err := s.loadSettings()
	if err != nil {
		return Status{}, err
	}

	diskTarget := existingAncestor(cfg.ArtifactsRoot)
	snap, err := s.readSysmonFn(diskTarget)
	if err != nil {
		return Status{}, err
	}

	totalMemGB := float64(snap.TotalMemBytes) / gibBytes
	freeDiskGB := float64(snap.FreeDiskBytes) / gibBytes

	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	quantizePath, convertScript := FindLlamaCPP(cfg.CustomLlamaCPPDir, os.Getenv("PATH"), s.brewPrefixes)

	status := Status{
		ArchSupported:     runtime.GOOS == "darwin" && snap.Arch == "arm64",
		Arch:              snap.Arch,
		ChipName:          snap.ChipName,
		TotalMemGB:        totalMemGB,
		FreeDiskGB:        freeDiskGB,
		MemoryTier:        ClassifyMemoryTier(totalMemGB),
		UVPath:            uvPath,
		UVSource:          uvSource,
		LlamaQuantizePath: quantizePath,
		ConvertScriptPath: convertScript,
	}

	if ollamaPath, err := s.lookPathFn("ollama"); err == nil {
		status.OllamaPath = ollamaPath
	}

	payload, ok, err := s.probeMLXVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	if ok {
		status.PythonVersion = payload.PythonVersion
		status.MLXVersion = payload.MLXVersion
		status.MLXLMVersion = payload.MLXLMVersion
		status.MLXVenvReady = payload.MLXLMVersion != ""
	}

	ggufReady, err := s.probeGGUFVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	status.GGUFVenvReady = ggufReady

	status.KBModelName = DefaultKBEmbedModel
	kbPayload, kbOK, err := s.probeKBVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	if kbOK {
		status.KBVenvReady = kbPayload.FastEmbed && kbPayload.PyPDF && kbPayload.Docx
		status.KBModelReady = kbPayload.ModelReady
		status.KBPackages = formatKBPackages(kbPayload)
	}

	if err := ctx.Err(); err != nil {
		return Status{}, err
	}

	cp := status
	s.lastStatusMu.Lock()
	s.lastStatus = &cp
	s.lastStatusMu.Unlock()

	return status, nil
}

func (s *Service) loadSettings() (config.Settings, error) {
	if s.settings == nil {
		return config.DefaultSettings(s.paths), nil
	}
	return s.settings.Load()
}

func (s *Service) resolveUV(customUVPath string) (string, string) {
	if s.exePathFn != nil {
		if exePath, err := s.exePathFn(); err == nil {
			if bundled := ResolveBundledUV(exePath); bundled != "" {
				return bundled, UVSourceBundled
			}
		}
	}

	if custom := strings.TrimSpace(customUVPath); isExecutableFile(custom) {
		return filepath.Clean(custom), UVSourceCustom
	}

	if s.lookPathFn != nil {
		if sysPath, err := s.lookPathFn("uv"); err == nil && strings.TrimSpace(sysPath) != "" {
			return filepath.Clean(sysPath), UVSourceSystem
		}
	}

	return "", UVSourceMissing
}

func (s *Service) probeMLXVenv(ctx context.Context) (runtimeProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return runtimeProbePayload{}, false, err
	}
	pythonPath := s.MLXPythonPath()
	probeScript := filepath.Join(s.paths.ScriptsDir, "runtime_probe.py")
	if !isExecutableFile(pythonPath) || !isRegularFile(probeScript) {
		return runtimeProbePayload{}, false, nil
	}

	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, probeScript)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return runtimeProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return runtimeProbePayload{}, false, probeCtx.Err()
		}
		return runtimeProbePayload{}, false, nil
	}

	var payload runtimeProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return runtimeProbePayload{}, false, nil
	}
	return payload, true, nil
}

func (s *Service) probeGGUFVenv(ctx context.Context) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	pythonPath := s.GGUFPythonPath()
	if !isExecutableFile(pythonPath) {
		return false, nil
	}

	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, "-c", ggufProbeScript)
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return false, probeCtx.Err()
		}
		return false, nil
	}
	return true, nil
}

func (s *Service) probeKBVenv(ctx context.Context) (kbProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return kbProbePayload{}, false, err
	}
	pythonPath := s.KBPythonPath()
	helperScript := filepath.Join(s.paths.ScriptsDir, "kb_helper.py")
	if !isExecutableFile(pythonPath) || !isRegularFile(helperScript) {
		return kbProbePayload{}, false, nil
	}

	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(
		probeCtx,
		pythonPath,
		helperScript,
		"probe",
		"--model="+DefaultKBEmbedModel,
		"--cache-dir="+s.paths.KBModelsDir,
	)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return kbProbePayload{}, false, ctx.Err()
		}
		if probeCtx.Err() != nil {
			return kbProbePayload{}, false, probeCtx.Err()
		}
		return kbProbePayload{}, false, nil
	}

	var payload kbProbePayload
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &payload); err != nil {
		return kbProbePayload{}, false, nil
	}
	return payload, true, nil
}

func formatKBPackages(p kbProbePayload) string {
	var pkgs []string
	if p.FastEmbed {
		pkgs = append(pkgs, "fastembed")
	}
	if p.PyPDF {
		pkgs = append(pkgs, "pypdf")
	}
	if p.Docx {
		pkgs = append(pkgs, "python-docx")
	}
	return strings.Join(pkgs, ", ")
}

func (s *Service) cachedStatus() *Status {
	s.lastStatusMu.RLock()
	defer s.lastStatusMu.RUnlock()
	if s.lastStatus == nil {
		return nil
	}
	cp := *s.lastStatus
	return &cp
}

func (s *Service) trackTaskID(id string) {
	if id == "" {
		return
	}
	s.logsMu.Lock()
	defer s.logsMu.Unlock()
	s.recentTaskIDs = append(s.recentTaskIDs, id)
	if len(s.recentTaskIDs) > maxTrackedTasks {
		s.recentTaskIDs = s.recentTaskIDs[len(s.recentTaskIDs)-maxTrackedTasks:]
	}
}

func (s *Service) appendFallbackLog(entry string) {
	s.logsMu.Lock()
	defer s.logsMu.Unlock()
	s.fallbackLogs = append(s.fallbackLogs, entry)
	if len(s.fallbackLogs) > maxFallbackLogs {
		s.fallbackLogs = s.fallbackLogs[len(s.fallbackLogs)-maxFallbackLogs:]
	}
}

func (s *Service) snapshotFallbackLogs() []string {
	s.logsMu.Lock()
	defer s.logsMu.Unlock()
	out := make([]string, len(s.fallbackLogs))
	copy(out, s.fallbackLogs)
	return out
}

func (s *Service) snapshotTaskIDs() []string {
	s.logsMu.Lock()
	defer s.logsMu.Unlock()
	out := make([]string, len(s.recentTaskIDs))
	copy(out, s.recentTaskIDs)
	return out
}

func existingAncestor(path string) string {
	cleaned := strings.TrimSpace(path)
	if cleaned == "" {
		return "/"
	}
	cur := filepath.Clean(cleaned)
	for {
		if _, err := os.Stat(cur); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "/"
		}
		cur = parent
	}
}
