package env

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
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

// Status 描述硬件架构、内存/显存、磁盘空间、uv 来源、GPU Provider 及运行时虚拟环境就绪状态。
type Status struct {
	ArchSupported     bool                `json:"arch_supported"`
	Arch              string              `json:"arch"`
	ChipName          string              `json:"chip_name"`
	TotalMemGB        float64             `json:"total_mem_gb"`
	FreeDiskGB        float64             `json:"free_disk_gb"`
	MemoryTier        string              `json:"memory_tier"`
	UVPath            string              `json:"uv_path"`
	UVSource          string              `json:"uv_source"`
	MLXVenvReady      bool                `json:"mlx_venv_ready"`
	MLXLMVersion      string              `json:"mlx_lm_version"`
	MLXVersion        string              `json:"mlx_version"`
	PythonVersion     string              `json:"python_version"`
	LlamaQuantizePath string              `json:"llama_quantize_path"`
	ConvertScriptPath string              `json:"convert_script_path"`
	GGUFVenvReady     bool                `json:"gguf_venv_ready"`
	KBVenvReady       bool                `json:"kb_venv_ready"`
	KBModelReady      bool                `json:"kb_model_ready"`
	KBModelName       string              `json:"kb_model_name"`
	KBPackages        string              `json:"kb_packages"`
	ASRVenvReady      bool                `json:"asr_venv_ready"`
	ASRPackages       string              `json:"asr_packages"`
	TTSVenvReady      bool                `json:"tts_venv_ready"`
	TTSPackages       string              `json:"tts_packages"`
	EspeakFound       bool                `json:"espeak_found"`
	EspeakPath        string              `json:"espeak_path"`
	VLMVenvReady              bool                `json:"vlm_venv_ready"`
	VLMVersion                string              `json:"vlm_version"`
	TorchPillowReady          bool                `json:"torch_pillow_ready"`
	MLXAudioVenvReady         bool                `json:"mlx_audio_venv_ready"`
	MLXAudioVersion           string              `json:"mlx_audio_version"`
	QwenAudioVenvReady        bool                `json:"qwen_audio_venv_ready"`
	QwenAudioPackages         string              `json:"qwen_audio_packages"`
	QwenAudioProvider         string              `json:"qwen_audio_provider"`
	QwenAudioProviderMismatch bool                `json:"qwen_audio_provider_mismatch"`
	OllamaPath                string              `json:"ollama_path"`
	Platform          string              `json:"platform"`
	Backend           string              `json:"backend"`
	Provider          string              `json:"provider"`
	InstalledProvider string              `json:"installed_provider"`
	ProviderMismatch  bool                `json:"provider_mismatch"`
	OSVersion         string              `json:"os_version"`
	GPUCandidates     []GPUInfo           `json:"gpu_candidates"`
	SelectedGPU       *GPUInfo            `json:"selected_gpu,omitempty"`
	VRAMGB            float64             `json:"vram_gb"`
	RuntimeVenvReady  bool                `json:"runtime_venv_ready"`
	TorchVersion      string              `json:"torch_version"`
	LlamaServerPath   string              `json:"llama_server_path"`
	Capabilities      BackendCapabilities `json:"capabilities"`
}

// Service 提供环境自检、独立虚拟环境安装、HF 环境变量构建及诊断包导出能力。
type Service struct {
	paths    config.Paths
	settings *config.Store
	tokens   config.TokenStore
	tasks    *task.Manager

	// 测试注入钩子，默认使用真实系统实现。
	goos                string
	exePathFn           func() (string, error)
	readSysmonFn        func(diskPath string) (sysmon.Snapshot, error)
	lookPathFn          func(file string) (string, error)
	detectGPUsFn        func(ctx context.Context) []GPUInfo
	probeTorchVenvFn    func(ctx context.Context) (runtimeProbePayload, bool, error)
	convertScriptURL    string
	convertScriptSHA256 string
	brewPrefixes        []string
	runProcessFn        func(ctx context.Context, spec task.ProcessSpec, onLine func(stream, line string)) error

	mlxInstallMu   sync.Mutex
	torchInstallMu sync.Mutex
	ggufInstallMu  sync.Mutex
	kbInstallMu    sync.Mutex
	asrInstallMu   sync.Mutex
	ttsInstallMu       sync.Mutex
	vlmInstallMu       sync.Mutex
	mlxAudioInstallMu  sync.Mutex
	qwenAudioInstallMu sync.Mutex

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
	TorchVersion        string `json:"torch_version"`
	CUDAAvailable       bool   `json:"cuda_available"`
	XPUAvailable        bool   `json:"xpu_available"`
	DMLAvailable        bool   `json:"dml_available"`
	ROCmVersion         string `json:"rocm_version"`
	BitsAndBytesVersion string `json:"bitsandbytes_version"`
	PEFTVersion         string `json:"peft_version"`
	TRLVersion          string `json:"trl_version"`
	GGUFVersion         string `json:"gguf_version"`
	DeviceName          string `json:"device_name"`
	BackendError        string `json:"backend_error"`
}

type providerState struct {
	Provider      string          `json:"provider"`
	TorchVersion  string          `json:"torch_version"`
	CUDAAvailable *bool           `json:"cuda_available,omitempty"`
	InstalledAt   json.RawMessage `json:"installed_at,omitempty"`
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
		goos:         runtime.GOOS,
		exePathFn:    os.Executable,
		readSysmonFn: sysmon.Read,
		lookPathFn:   exec.LookPath,
		detectGPUsFn: DetectWindowsGPUs,
		runProcessFn: task.RunProcess,
	}
}

func (s *Service) effectiveGOOS() string {
	if s.goos != "" {
		return s.goos
	}
	return runtime.GOOS
}

// Backend 返回当前平台对应的训练/推理运行时后端（darwin 为 "mlx"，windows 为 "torch"）。
func (s *Service) Backend() string {
	if s.effectiveGOOS() == "windows" {
		return "torch"
	}
	return "mlx"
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
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.MLXVenvDir)
}

// TorchPythonPath 返回独立 PyTorch 虚拟环境内的 Python 可执行文件路径。
func (s *Service) TorchPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.TorchVenvDir)
}

// RuntimePythonPath 返回当前平台主力运行时虚拟环境内的 Python 可执行文件路径。
func (s *Service) RuntimePythonPath() string {
	if s.effectiveGOOS() == "windows" {
		return s.TorchPythonPath()
	}
	return s.MLXPythonPath()
}

// GGUFPythonPath 返回独立 GGUF 转换虚拟环境内的 Python 可执行文件路径。
func (s *Service) GGUFPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.GGUFVenvDir)
}

// KBPythonPath 返回独立知识库轻量虚拟环境内的 Python 可执行文件路径。
func (s *Service) KBPythonPath() string {
	return VenvPythonPathForOS(s.effectiveGOOS(), s.paths.KBVenvDir)
}

// HasGGUFDepsInTorchVenv 检测 torch-venv 中是否已安装 GGUF 转换所需的全部核心依赖包。
func (s *Service) HasGGUFDepsInTorchVenv(ctx context.Context) (bool, error) {
	return s.probeGGUFDepsAt(ctx, s.TorchPythonPath())
}

// KBModelsDir 返回知识库本地向量模型缓存目录路径。
func (s *Service) KBModelsDir() string {
	return s.paths.KBModelsDir
}

// HFEnv 返回注入了 HF_ENDPOINT、HF_HUB_DISABLE_TELEMETRY=1、HF_HUB_DISABLE_XET=1 及可选 HF_TOKEN 的子进程环境变量列表。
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
		"HF_HUB_DISABLE_XET":       "1",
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

	goos := s.effectiveGOOS()
	uvPath, uvSource := s.resolveUV(cfg.CustomUVPath)
	llamaPaths := FindLlamaCPPForOS(goos, cfg.CustomLlamaCPPDir, s.paths.GGUFToolsDir, os.Getenv("PATH"), s.brewPrefixes)

	status := Status{
		Arch:              snap.Arch,
		ChipName:          snap.ChipName,
		TotalMemGB:        totalMemGB,
		FreeDiskGB:        freeDiskGB,
		MemoryTier:        ClassifyMemoryTier(totalMemGB),
		UVPath:            uvPath,
		UVSource:          uvSource,
		LlamaQuantizePath: llamaPaths.QuantizePath,
		LlamaServerPath:   llamaPaths.ServerPath,
		ConvertScriptPath: llamaPaths.ConvertScriptPath,
		Platform:          goos,
		Backend:           s.Backend(),
		OSVersion:         snap.OSVersion,
	}

	if ollamaPath, err := s.lookPathFn("ollama"); err == nil {
		status.OllamaPath = ollamaPath
	}

	if goos == "windows" {
		status.ArchSupported = snap.Arch == "amd64"
		var gpus []GPUInfo
		if s.detectGPUsFn != nil {
			gpus = s.detectGPUsFn(ctx)
		}
		status.GPUCandidates = gpus
		selected, provider := SelectGPUAndProvider(gpus, cfg.PreferredProvider, cfg.PreferredGPUIndex)
		status.SelectedGPU = selected
		status.Provider = provider
		if selected != nil {
			status.VRAMGB = selected.VRAMGB
		}
		status.Capabilities = BuildCapabilities("windows", provider, cfg.ExperimentalQLoRA, selected)

		state, hasState := readProviderState(s.paths.TorchVenvDir)
		if hasState {
			status.InstalledProvider = state.Provider
		}

		payload, ok, err := s.probeTorchVenv(ctx)
		if err != nil {
			return Status{}, err
		}
		if ok {
			status.PythonVersion = payload.PythonVersion
			status.TorchVersion = payload.TorchVersion
		}

		if state.Provider != "" && status.Provider != "" && state.Provider != status.Provider {
			status.ProviderMismatch = true
			status.Capabilities.Warnings = append(
				status.Capabilities.Warnings,
				fmt.Sprintf("已安装的运行时后端为 %s，与当前目标后端 %s 不一致，请重新安装运行时环境。", status.InstalledProvider, status.Provider),
			)
		}
		status.RuntimeVenvReady = ok && payload.TorchVersion != "" && !status.ProviderMismatch && isTorchProviderReady(status.Provider, payload)

		if s.probeTorchVenvFn != nil {
			status.GGUFVenvReady = ok && payload.GGUFVersion != ""
		} else {
			ggufReady, err := s.HasGGUFDepsInTorchVenv(ctx)
			if err != nil {
				return Status{}, err
			}
			status.GGUFVenvReady = ggufReady
		}

		pillowReady, err := s.probeTorchPillow(ctx)
		if err != nil {
			return Status{}, err
		}
		status.TorchPillowReady = pillowReady
	} else {
		status.ArchSupported = goos == "darwin" && snap.Arch == "arm64"
		status.Provider = "mlx"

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
		status.RuntimeVenvReady = status.MLXVenvReady
		status.Capabilities = BuildCapabilities(goos, "mlx", false, nil)

		ggufReady, err := s.probeGGUFVenv(ctx)
		if err != nil {
			return Status{}, err
		}
		status.GGUFVenvReady = ggufReady

		vlmPayload, vlmOK, err := s.probeVLMVenv(ctx)
		if err != nil {
			return Status{}, err
		}
		if vlmOK && vlmPayload.Ready {
			status.VLMVenvReady = true
			status.VLMVersion = vlmPayload.Version
		}

		mlxAudioPayload, mlxAudioOK, err := s.probeMLXAudioVenv(ctx)
		if err != nil {
			return Status{}, err
		}
		if mlxAudioOK && mlxAudioPayload.MLXAudio && mlxAudioPayload.Soundfile && mlxAudioPayload.AV {
			status.MLXAudioVenvReady = true
			status.MLXAudioVersion = mlxAudioPayload.MLXAudioVersion
		}
	}

	qwenPayload, qwenOK, err := s.probeQwenAudioVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	if qwenOK {
		status.QwenAudioVenvReady = qwenPayload.QwenASR && qwenPayload.QwenTTS && qwenPayload.AV
		status.QwenAudioPackages = formatQwenAudioPackages(qwenPayload)
	}
	if qwenState, hasQwenState := readProviderState(s.paths.QwenAudioVenvDir); hasQwenState {
		status.QwenAudioProvider = qwenState.Provider
		if qwenState.Provider == "cuda" && qwenState.CUDAAvailable != nil && !*qwenState.CUDAAvailable {
			status.QwenAudioProvider = "cuda (回退cpu)"
		}
		status.QwenAudioProviderMismatch = computeQwenAudioMismatch(goos, qwenState.Provider, status.GPUCandidates)
	}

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

	asrPayload, asrOK, err := s.probeASRVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	if asrOK && asrPayload.FasterWhisper {
		status.ASRVenvReady = true
		status.ASRPackages = "faster-whisper"
	}

	if espeakPath := FindEspeakNGForOS(goos, os.Getenv("PATH"), defaultEspeakSearchDirs(goos)); espeakPath != "" {
		status.EspeakFound = true
		status.EspeakPath = espeakPath
	}

	ttsPayload, ttsOK, err := s.probeTTSVenv(ctx)
	if err != nil {
		return Status{}, err
	}
	if ttsOK {
		status.TTSVenvReady = ttsPayload.Kokoro && ttsPayload.Soundfile
		status.TTSPackages = formatTTSPackages(ttsPayload)
		if !status.EspeakFound && ttsPayload.EspeakFound && strings.TrimSpace(ttsPayload.EspeakPath) != "" {
			status.EspeakFound = true
			status.EspeakPath = ttsPayload.EspeakPath
		}
	}

	if err := ctx.Err(); err != nil {
		return Status{}, err
	}

	cp := cloneStatus(status)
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
	goos := s.effectiveGOOS()
	if s.exePathFn != nil {
		if exePath, err := s.exePathFn(); err == nil {
			if bundled := ResolveBundledUVForOS(goos, exePath); bundled != "" {
				return bundled, UVSourceBundled
			}
		}
	}

	if custom := strings.TrimSpace(customUVPath); IsExecutableFileForOS(goos, custom) {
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
	return s.probeRuntimeVenvAt(ctx, s.MLXPythonPath())
}

func (s *Service) probeTorchVenv(ctx context.Context) (runtimeProbePayload, bool, error) {
	if s.probeTorchVenvFn != nil {
		if err := ctx.Err(); err != nil {
			return runtimeProbePayload{}, false, err
		}
		return s.probeTorchVenvFn(ctx)
	}
	return s.probeRuntimeVenvAt(ctx, s.TorchPythonPath())
}

func (s *Service) probeRuntimeVenvAt(ctx context.Context, pythonPath string) (runtimeProbePayload, bool, error) {
	if err := ctx.Err(); err != nil {
		return runtimeProbePayload{}, false, err
	}
	probeScript := filepath.Join(s.paths.ScriptsDir, "runtime_probe.py")
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) || !isRegularFile(probeScript) {
		return runtimeProbePayload{}, false, nil
	}

	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, probeScript)
	HideCmdWindow(cmd)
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
	return s.probeGGUFDepsAt(ctx, s.GGUFPythonPath())
}

func (s *Service) probeGGUFDepsAt(ctx context.Context, pythonPath string) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if !IsExecutableFileForOS(s.effectiveGOOS(), pythonPath) {
		return false, nil
	}

	probeCtx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, pythonPath, "-c", ggufProbeScript)
	HideCmdWindow(cmd)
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

func readProviderState(torchVenvDir string) (providerState, bool) {
	if strings.TrimSpace(torchVenvDir) == "" {
		return providerState{}, false
	}
	data, err := os.ReadFile(filepath.Join(torchVenvDir, "provider_state.json"))
	if err != nil {
		return providerState{}, false
	}
	var st providerState
	if err := json.Unmarshal(data, &st); err != nil {
		return providerState{}, false
	}
	st.Provider = strings.ToLower(strings.TrimSpace(st.Provider))
	st.TorchVersion = strings.TrimSpace(st.TorchVersion)
	return st, true
}

func isTorchProviderReady(provider string, payload runtimeProbePayload) bool {
	switch strings.ToLower(strings.TrimSpace(provider)) {
	case "cuda":
		return payload.CUDAAvailable
	case "xpu":
		return payload.XPUAvailable
	case "rocm":
		return payload.CUDAAvailable && payload.ROCmVersion != ""
	case "directml":
		return payload.DMLAvailable
	case "cpu":
		return true
	default:
		return false
	}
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
	HideCmdWindow(cmd)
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

// CachedStatus 返回最近一次环境自检结果的深拷贝；尚无缓存时返回 (Status{}, false)。
func (s *Service) CachedStatus() (Status, bool) {
	s.lastStatusMu.RLock()
	defer s.lastStatusMu.RUnlock()
	if s.lastStatus == nil {
		return Status{}, false
	}
	return cloneStatus(*s.lastStatus), true
}

func (s *Service) cachedStatus() *Status {
	st, ok := s.CachedStatus()
	if !ok {
		return nil
	}
	return &st
}

func cloneStatus(src Status) Status {
	cp := src
	if src.GPUCandidates != nil {
		cp.GPUCandidates = make([]GPUInfo, len(src.GPUCandidates))
		copy(cp.GPUCandidates, src.GPUCandidates)
	}
	if src.SelectedGPU != nil {
		gpu := *src.SelectedGPU
		cp.SelectedGPU = &gpu
	}
	if src.Capabilities.Warnings != nil {
		cp.Capabilities.Warnings = make([]string, len(src.Capabilities.Warnings))
		copy(cp.Capabilities.Warnings, src.Capabilities.Warnings)
	}
	return cp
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
		return volumeRoot("")
	}
	cur := filepath.Clean(cleaned)
	for {
		if _, err := os.Stat(cur); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return volumeRoot(cur)
		}
		cur = parent
	}
}
