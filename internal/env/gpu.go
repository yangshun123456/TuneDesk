package env

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"mlx-workbench/internal/sysmon"
	"mlx-workbench/internal/task"
)

const (
	// wmiAdapterRAMCapThreshold 用于识别 Win32_VideoController.AdapterRAM 的 32 位 ~4 GiB 上限截断。
	wmiAdapterRAMCapThreshold uint64 = 4290000000
	windowsGPUProbeTimeout           = 5 * time.Second
)

const win32VideoPowerShellScript = `$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$regMap = @{}
Get-ChildItem -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue |
  Where-Object { $_.PSChildName -match '^\d{4}$' } |
  ForEach-Object {
    $p = Get-ItemProperty -Path $_.PSPath -ErrorAction SilentlyContinue
    if ($p -and $p.DriverDesc) {
      $mem = $p.'HardwareInformation.qwMemorySize'
      if ($mem -is [byte[]]) {
        if ($mem.Length -ge 8) { $mem = [BitConverter]::ToUInt64($mem, 0) }
        elseif ($mem.Length -eq 4) { $mem = [BitConverter]::ToUInt32($mem, 0) }
        else { $mem = 0 }
      }
      if ($mem -gt 0) {
        $key = ([string]$p.DriverDesc).Trim().ToLowerInvariant()
        if (-not $regMap.ContainsKey($key) -or $mem -gt $regMap[$key]) {
          $regMap[$key] = [uint64]$mem
        }
      }
    }
  }
$list = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object {
  $k = ([string]$_.Name).Trim().ToLowerInvariant()
  $regMem = if ($regMap.ContainsKey($k)) { $regMap[$k] } else { 0 }
  [PSCustomObject]@{
    Name = $_.Name
    AdapterRAM = $_.AdapterRAM
    RegistryVRAMBytes = $regMem
    DriverVersion = $_.DriverVersion
    PNPDeviceID = $_.PNPDeviceID
    AdapterCompatibility = $_.AdapterCompatibility
    VideoProcessor = $_.VideoProcessor
  }
})
$list | ConvertTo-Json -Compress -Depth 3`

var (
	reWinVersion     = regexp.MustCompile(`(\d+)\.(\d+)\.(\d+)`)
	reCUDAVersion    = regexp.MustCompile(`(?i)CUDA\s+Version:\s*([0-9]+(?:\.[0-9]+)?)`)
	reNvidiaMemValue = regexp.MustCompile(`(?i)^([0-9]+(?:\.[0-9]+)?)\s*(mib|mb|gib|gb|kib|kb|b)?$`)
	reNormStrip      = regexp.MustCompile(`\((?:r|tm)\)|\b(?:corporation|corp\.?|inc\.?)\b`)
	reMultiSpace     = regexp.MustCompile(`\s+`)

	reIntelDiscreteArc = regexp.MustCompile(`(?i)\barc\b.*(?:\b[ab]\d{3}\b|\bpro\s+[ab]\d{2,3}\b)`)
	reAMDDiscrete      = regexp.MustCompile(`(?i)\brx\s*\d{3,4}\b|\bradeon\s+pro\s+(?:w|v)\d|\bradeon\s+vii\b|\bvega\s+(?:56|64)\b|\binstinct\b`)

	// 保守的 AMD 官方 Windows ROCm 支持列表（仅匹配 Win11 下明确列出的消费级/工作站与 Ryzen AI 300/Max）。
	officialWinROCmPatterns = []*regexp.Regexp{
		regexp.MustCompile(`(?i)\brx\s*7900\s*(?:xtx|xt|gre)\b`),
		regexp.MustCompile(`(?i)\brx\s*7800\s*xt\b`),
		regexp.MustCompile(`(?i)\brx\s*7700\s*xt\b`),
		regexp.MustCompile(`(?i)\brx\s*7600\s*xt\b`),
		regexp.MustCompile(`(?i)\bradeon\s+pro\s+w7[5-9]00\b`),
		regexp.MustCompile(`(?i)\brx\s*9070(?:\s*(?:xt|gre))?\b`),
		regexp.MustCompile(`(?i)\brx\s*9060\s*xt\b`),
		regexp.MustCompile(`(?i)\bradeon\s+ai\s+pro\s+r9700\b`),
		regexp.MustCompile(`(?i)\bryzen\s+ai\s+max\+?\s*3\d{2}\b`),
		regexp.MustCompile(`(?i)\bryzen\s+ai\s+[579]\s+(?:hx\s+)?3\d{2}\b`),
		regexp.MustCompile(`(?i)\bradeon(?:\(tm\))?\s*80[456]0s\b`),
	}
)

// GPUInfo 描述探测到的单个显卡候选及推荐后端信息。
type GPUInfo struct {
	Index               int     `json:"index"`
	Name                string  `json:"name"`
	Vendor              string  `json:"vendor"` // nvidia | intel | amd | apple | unknown
	VRAMBytes           uint64  `json:"vram_bytes"`
	VRAMGB              float64 `json:"vram_gb"`
	VRAMUncertain       bool    `json:"vram_uncertain"`
	IsDiscrete          bool    `json:"is_discrete"`
	DriverVersion       string  `json:"driver_version"`
	ArchTag             string  `json:"arch_tag"`
	CUDAVersion         string  `json:"cuda_version"`
	RecommendedProvider string  `json:"recommended_provider"` // cuda | xpu | rocm | directml | cpu
	ProviderNote        string  `json:"provider_note"`
}

// BackendCapabilities 描述当前平台与 Provider 下的训练、导出能力开关及空间要求。
type BackendCapabilities struct {
	Backend            string   `json:"backend"`  // mlx | torch
	Provider           string   `json:"provider"` // mlx | cuda | xpu | rocm | directml | cpu
	SupportsLoRA       bool     `json:"supports_lora"`
	SupportsDoRA       bool     `json:"supports_dora"`
	SupportsQLoRA      bool     `json:"supports_qlora"`
	QLoRAExperimental  bool     `json:"qlora_experimental"`
	SupportsBF16       bool     `json:"supports_bf16"`
	SupportsFP16       bool     `json:"supports_fp16"`
	SupportsConvertMLX bool     `json:"supports_convert_mlx"`
	SupportsNativeGGUF bool     `json:"supports_native_gguf"`
	MaxRecommendedB    float64  `json:"max_recommended_params_b"`
	InstallSizeHintGB  string   `json:"install_size_hint_gb"`
	RequiredFreeDiskGB float64  `json:"required_free_disk_gb"`
	Warnings           []string `json:"warnings"`
}

type flexUint64 uint64

func (v *flexUint64) UnmarshalJSON(data []byte) error {
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" || trimmed == "null" {
		*v = 0
		return nil
	}
	if strings.HasPrefix(trimmed, `"`) {
		var s string
		if err := json.Unmarshal(data, &s); err != nil {
			return err
		}
		s = strings.TrimSpace(s)
		if s == "" {
			*v = 0
			return nil
		}
		parsed, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			*v = 0
			return nil
		}
		*v = flexUint64(parsed)
		return nil
	}
	if parsed, err := strconv.ParseUint(trimmed, 10, 64); err == nil {
		*v = flexUint64(parsed)
		return nil
	}
	if f, err := strconv.ParseFloat(trimmed, 64); err == nil && f >= 0 {
		*v = flexUint64(f)
		return nil
	}
	*v = 0
	return nil
}

type win32VideoRecord struct {
	Name                 string     `json:"Name"`
	AdapterRAM           flexUint64 `json:"AdapterRAM"`
	RegistryVRAMBytes    flexUint64 `json:"RegistryVRAMBytes"`
	DriverVersion        string     `json:"DriverVersion"`
	PNPDeviceID          string     `json:"PNPDeviceID"`
	AdapterCompatibility string     `json:"AdapterCompatibility"`
	VideoProcessor       string     `json:"VideoProcessor"`
	ArchTag              string     `json:"ArchTag"`
	CUDAVersion          string     `json:"CUDAVersion"`
}

// IsWindows11OrNewer 判断给定的 Windows 版本字符串是否达到 Windows 11（Build >= 22000）。
func IsWindows11OrNewer(osVersion string) bool {
	m := reWinVersion.FindStringSubmatch(osVersion)
	if len(m) != 4 {
		return false
	}
	major, err1 := strconv.Atoi(m[1])
	build, err2 := strconv.Atoi(m[3])
	if err1 != nil || err2 != nil {
		return false
	}
	if major > 10 {
		return true
	}
	return major == 10 && build >= 22000
}

// IsOfficialWindowsROCmGPU 以保守白名单判断 AMD 显卡与系统是否命中官方 Windows ROCm 支持列表。
func IsOfficialWindowsROCmGPU(name, archTag, osVersion string) bool {
	if !IsWindows11OrNewer(osVersion) {
		return false
	}
	arch := strings.ToLower(strings.TrimSpace(archTag))
	// 明确排除 RDNA2/RDNA1/更早期架构（如 RX 6750 GRE 对应 gfx1031）。
	if strings.HasPrefix(arch, "gfx10") || strings.HasPrefix(arch, "gfx9") || strings.HasPrefix(arch, "gfx8") {
		return false
	}
	normalized := strings.TrimSpace(name)
	for _, re := range officialWinROCmPatterns {
		if re.MatchString(normalized) {
			return true
		}
	}
	return false
}

// ParseNvidiaSMI 解析 nvidia-smi 横幅与 CSV 输出，提取显卡名称、精确显存、驱动与最高 CUDA 版本。
func ParseNvidiaSMI(output string) []GPUInfo {
	var bannerCUDA string
	if m := reCUDAVersion.FindStringSubmatch(output); len(m) == 2 {
		bannerCUDA = strings.TrimSpace(m[1])
	}

	var gpus []GPUInfo
	lines := strings.Split(strings.ReplaceAll(output, "\r\n", "\n"), "\n")
	for _, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "|") || strings.HasPrefix(line, "+") || strings.HasPrefix(line, "=") {
			continue
		}
		if !strings.Contains(line, ",") {
			continue
		}
		fields, err := csv.NewReader(strings.NewReader(line)).Read()
		if err != nil || len(fields) < 3 {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimSpace(fields[0]))
		if err != nil {
			continue
		}
		name := strings.TrimSpace(fields[1])
		if name == "" {
			continue
		}
		vramBytes, uncertain := parseNvidiaMemoryBytes(fields[2])
		driverVer := ""
		if len(fields) >= 4 {
			driverVer = strings.TrimSpace(fields[3])
		}
		cudaVer := bannerCUDA
		if len(fields) >= 5 {
			if col := strings.TrimSpace(fields[4]); col != "" && !strings.EqualFold(col, "[N/A]") {
				cudaVer = col
			}
		}

		gpu := GPUInfo{
			Index:         idx,
			Name:          name,
			Vendor:        "nvidia",
			VRAMBytes:     vramBytes,
			VRAMGB:        bytesToRoundedGB(vramBytes),
			VRAMUncertain: uncertain,
			IsDiscrete:    true,
			DriverVersion: driverVer,
			CUDAVersion:   cudaVer,
		}
		classifyGPUProvider(&gpu, "")
		gpus = append(gpus, gpu)
	}
	return gpus
}

// ParseWin32VideoJSON 解析 PowerShell ConvertTo-Json 输出的 Win32_VideoController 记录（兼容单对象与数组）。
func ParseWin32VideoJSON(output string, osVersion string) []GPUInfo {
	cleaned := strings.TrimPrefix(output, "\xef\xbb\xbf")
	cleaned = strings.TrimSpace(cleaned)
	if cleaned == "" || cleaned == "null" {
		return nil
	}

	var records []win32VideoRecord
	if strings.HasPrefix(cleaned, "[") {
		if err := json.Unmarshal([]byte(cleaned), &records); err != nil {
			return nil
		}
	} else {
		var single win32VideoRecord
		if err := json.Unmarshal([]byte(cleaned), &single); err != nil {
			return nil
		}
		records = []win32VideoRecord{single}
	}

	gpus := make([]GPUInfo, 0, len(records))
	for _, rec := range records {
		name := strings.TrimSpace(rec.Name)
		if name == "" {
			continue
		}
		vendor := detectGPUVendor(name, rec.PNPDeviceID, rec.AdapterCompatibility)
		archTag := strings.TrimSpace(rec.ArchTag)
		if archTag == "" && vendor == "amd" {
			archTag = inferAMDArchTag(name, rec.PNPDeviceID)
		}

		vramBytes, uncertain := resolveWMIVRAM(uint64(rec.RegistryVRAMBytes), uint64(rec.AdapterRAM))
		gpu := GPUInfo{
			Index:         len(gpus),
			Name:          name,
			Vendor:        vendor,
			VRAMBytes:     vramBytes,
			VRAMGB:        bytesToRoundedGB(vramBytes),
			VRAMUncertain: uncertain,
			IsDiscrete:    isDiscreteGPU(vendor, name),
			DriverVersion: strings.TrimSpace(rec.DriverVersion),
			ArchTag:       archTag,
			CUDAVersion:   strings.TrimSpace(rec.CUDAVersion),
		}
		classifyGPUProvider(&gpu, osVersion)
		gpus = append(gpus, gpu)
	}
	return gpus
}

// MergeGPUCandidates 将 nvidia-smi 精确显存/驱动/CUDA 信息合并进 WMI 列表，并统一重排索引与推荐后端。
func MergeGPUCandidates(nvsmi, wmi []GPUInfo, osVersion string) []GPUInfo {
	merged := make([]GPUInfo, len(wmi))
	copy(merged, wmi)
	matched := make([]bool, len(merged))

	for _, nv := range nvsmi {
		normNV := normalizeGPUName(nv.Name)
		targetIdx := -1
		// 先执行精确归一化名称匹配，避免 RTX 4070 误匹配到 RTX 4070 Ti。
		for i := range merged {
			if matched[i] {
				continue
			}
			if merged[i].Vendor != "nvidia" && merged[i].Vendor != "unknown" {
				continue
			}
			normWMI := normalizeGPUName(merged[i].Name)
			if normNV != "" && normWMI == normNV {
				targetIdx = i
				break
			}
		}
		if targetIdx < 0 && normNV != "" {
			for i := range merged {
				if matched[i] {
					continue
				}
				if merged[i].Vendor != "nvidia" && merged[i].Vendor != "unknown" {
					continue
				}
				normWMI := normalizeGPUName(merged[i].Name)
				if normWMI != "" && (strings.Contains(normWMI, normNV) || strings.Contains(normNV, normWMI)) {
					targetIdx = i
					break
				}
			}
		}

		if targetIdx >= 0 {
			matched[targetIdx] = true
			dst := &merged[targetIdx]
			dst.Vendor = "nvidia"
			dst.IsDiscrete = true
			if nv.VRAMBytes > 0 {
				dst.VRAMBytes = nv.VRAMBytes
				dst.VRAMGB = bytesToRoundedGB(nv.VRAMBytes)
				dst.VRAMUncertain = nv.VRAMUncertain
			}
			if !isPlaceholderDriverVersion(nv.DriverVersion) {
				dst.DriverVersion = nv.DriverVersion
			}
			if nv.CUDAVersion != "" {
				dst.CUDAVersion = nv.CUDAVersion
			}
		} else {
			cp := nv
			cp.Vendor = "nvidia"
			cp.IsDiscrete = true
			merged = append(merged, cp)
		}
	}

	for i := range merged {
		merged[i].Index = i
		classifyGPUProvider(&merged[i], osVersion)
	}
	return merged
}

func isPlaceholderDriverVersion(v string) bool {
	trimmed := strings.ToLower(strings.TrimSpace(v))
	return trimmed == "" || trimmed == "[n/a]" || trimmed == "[not supported]" || trimmed == "n/a"
}

// SelectGPUAndProvider 根据首选策略与硬件优先级从候选列表中选择显卡及最终 Provider。
func SelectGPUAndProvider(gpus []GPUInfo, preferredProvider string, preferredIndex int) (selected *GPUInfo, provider string) {
	pref := strings.ToLower(strings.TrimSpace(preferredProvider))
	if len(gpus) == 0 {
		if pref != "" {
			return nil, pref
		}
		return nil, "cpu"
	}

	if preferredIndex >= 0 {
		for i := range gpus {
			if gpus[i].Index == preferredIndex {
				cp := gpus[i]
				if pref != "" {
					return &cp, pref
				}
				if cp.RecommendedProvider != "" {
					return &cp, cp.RecommendedProvider
				}
				return &cp, "cpu"
			}
		}
	}

	if pref == "cpu" {
		return nil, "cpu"
	}

	if pref != "" {
		bestIdx := -1
		for i := range gpus {
			if !matchesPreferredProvider(gpus[i], pref) {
				continue
			}
			if bestIdx < 0 || isBetterGPU(gpus[i], gpus[bestIdx], pref) {
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			cp := gpus[bestIdx]
			return &cp, pref
		}
		if pref == "rocm" {
			// 无官方白名单 ROCm 显卡时，保留非白名单 AMD 显卡供显式覆盖，由 BuildCapabilities 输出风险告警。
			for i := range gpus {
				if gpus[i].Vendor != "amd" {
					continue
				}
				if bestIdx < 0 || isBetterGPU(gpus[i], gpus[bestIdx], pref) {
					bestIdx = i
				}
			}
			if bestIdx >= 0 {
				cp := gpus[bestIdx]
				return &cp, pref
			}
		}
		return nil, pref
	}

	bestIdx := 0
	for i := 1; i < len(gpus); i++ {
		if isBetterGPU(gpus[i], gpus[bestIdx], "") {
			bestIdx = i
		}
	}
	cp := gpus[bestIdx]
	prov := cp.RecommendedProvider
	if prov == "" {
		prov = "cpu"
	}
	return &cp, prov
}

// BuildCapabilities 返回指定平台与 Provider 下的能力矩阵、磁盘需求及风险告警。
func BuildCapabilities(goos, provider string, experimentalQLoRA bool, selected *GPUInfo) BackendCapabilities {
	prov := strings.ToLower(strings.TrimSpace(provider))
	if prov == "" {
		if goos == "darwin" {
			prov = "mlx"
		} else {
			prov = "cpu"
		}
	}

	var caps BackendCapabilities
	switch prov {
	case "mlx":
		caps = BackendCapabilities{
			Backend:            "mlx",
			Provider:           "mlx",
			SupportsLoRA:       true,
			SupportsDoRA:       true,
			SupportsQLoRA:      true,
			QLoRAExperimental:  false,
			SupportsBF16:       true,
			SupportsFP16:       true,
			SupportsConvertMLX: true,
			SupportsNativeGGUF: true,
			InstallSizeHintGB:  "约 0.5–1 GB",
			RequiredFreeDiskGB: 2,
		}
	case "cuda":
		caps = BackendCapabilities{
			Backend:            "torch",
			Provider:           "cuda",
			SupportsLoRA:       true,
			SupportsDoRA:       true,
			SupportsQLoRA:      true,
			QLoRAExperimental:  false,
			SupportsBF16:       true,
			SupportsFP16:       true,
			InstallSizeHintGB:  "约 3–4.5 GB",
			RequiredFreeDiskGB: 6,
		}
	case "xpu":
		caps = BackendCapabilities{
			Backend:            "torch",
			Provider:           "xpu",
			SupportsLoRA:       true,
			SupportsDoRA:       false,
			SupportsQLoRA:      experimentalQLoRA,
			QLoRAExperimental:  true,
			SupportsBF16:       true,
			SupportsFP16:       true,
			InstallSizeHintGB:  "约 2.5–3.5 GB",
			RequiredFreeDiskGB: 5,
		}
		if experimentalQLoRA {
			caps.Warnings = append(caps.Warnings, "已开启 Intel XPU 实验性 QLoRA，如遇 bitsandbytes 算子报错请关闭后改用 FP16/BF16 LoRA。")
		} else {
			caps.Warnings = append(caps.Warnings, "Intel XPU 默认关闭 QLoRA 与 DoRA，可在设置中手动开启实验性 QLoRA。")
		}
	case "rocm":
		caps = BackendCapabilities{
			Backend:            "torch",
			Provider:           "rocm",
			SupportsLoRA:       true,
			SupportsDoRA:       false,
			SupportsQLoRA:      experimentalQLoRA,
			QLoRAExperimental:  true,
			SupportsBF16:       true,
			SupportsFP16:       true,
			InstallSizeHintGB:  "约 4–6 GB",
			RequiredFreeDiskGB: 8,
		}
		if experimentalQLoRA {
			caps.Warnings = append(caps.Warnings, "已开启 AMD ROCm 实验性 QLoRA，如遇兼容性问题请改用 BF16/FP16 LoRA。")
		} else {
			caps.Warnings = append(caps.Warnings, "AMD Windows ROCm 默认关闭 QLoRA 与 DoRA；如安装受上游版本影响，可在设置中覆盖 PyTorch 索引源。")
		}
		if goos == "windows" && (selected == nil || selected.Vendor != "amd" || selected.RecommendedProvider != "rocm") {
			caps.Warnings = append([]string{
				"当前显卡或操作系统不在 AMD 官方 Windows ROCm 支持白名单内，强行使用 ROCm 可能无法安装或运行失败；建议改用 DirectML 轻量兜底或 Ubuntu 原生 ROCm。",
			}, caps.Warnings...)
		}
	case "directml":
		caps = BackendCapabilities{
			Backend:            "torch",
			Provider:           "directml",
			SupportsLoRA:       true,
			SupportsDoRA:       false,
			SupportsQLoRA:      false,
			QLoRAExperimental:  false,
			SupportsBF16:       false,
			SupportsFP16:       true,
			MaxRecommendedB:    3,
			InstallSizeHintGB:  "约 1–1.8 GB",
			RequiredFreeDiskGB: 3,
			Warnings: []string{
				"DirectML 仅作为轻量兜底方案，建议用于 0.5B–3B 小模型 LoRA；不支持 QLoRA / DoRA / BF16，遇到 FP16 算子不支持时将自动回退 FP32。",
				"如需高速训练 7B 及以上模型或完整 QLoRA，建议使用 Ubuntu 双系统原生 ROCm 或 NVIDIA CUDA 环境。",
			},
		}
	default:
		caps = BackendCapabilities{
			Backend:            "torch",
			Provider:           "cpu",
			SupportsLoRA:       true,
			SupportsDoRA:       false,
			SupportsQLoRA:      false,
			QLoRAExperimental:  false,
			SupportsBF16:       false,
			SupportsFP16:       false,
			MaxRecommendedB:    1.5,
			InstallSizeHintGB:  "约 0.6–1.2 GB",
			RequiredFreeDiskGB: 2,
			Warnings: []string{
				"当前为纯 CPU 模式，训练速度较慢，仅建议用于 1.5B 以下小模型验证流程。",
			},
		}
	}

	if selected != nil && selected.VRAMUncertain {
		if selected.VRAMBytes == 0 {
			caps.Warnings = append(caps.Warnings, "当前未能读取到有效显存容量（WMI 返回值为 0），请在训练前手动确认显卡显存以避免估算偏差。")
		} else {
			caps.Warnings = append(caps.Warnings, "当前仅读取到约 4 GiB 的 WMI 显存上限值，实际显存容量可能大于此数值，请在训练前手动确认显卡显存以避免估算偏差。")
		}
	}
	return caps
}

// DetectWindowsGPUs 在 Windows 平台上融合 nvidia-smi 与 WMI/注册表显卡探测结果（每路探测均带 5s 超时）。
func DetectWindowsGPUs(ctx context.Context) []GPUInfo {
	if runtime.GOOS != "windows" {
		return nil
	}
	osVersion := ""
	if snap, err := sysmon.Read(""); err == nil {
		osVersion = snap.OSVersion
	}
	return detectWindowsGPUsWithOS(ctx, osVersion)
}

func detectWindowsGPUsWithOS(ctx context.Context, osVersion string) []GPUInfo {
	nvsmi := probeWindowsNvidiaSMI(ctx)
	wmi := probeWindowsWMI(ctx, osVersion)
	return MergeGPUCandidates(nvsmi, wmi, osVersion)
}

func probeWindowsNvidiaSMI(ctx context.Context) []GPUInfo {
	smiPath := findNvidiaSMIPath()
	if smiPath == "" {
		return nil
	}
	csvOut, err := runProbeCommand(ctx, smiPath, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits")
	if err != nil || strings.TrimSpace(csvOut) == "" {
		return nil
	}
	bannerOut, _ := runProbeCommand(ctx, smiPath)
	return ParseNvidiaSMI(bannerOut + "\n" + csvOut)
}

func findNvidiaSMIPath() string {
	if p, err := exec.LookPath("nvidia-smi"); err == nil && strings.TrimSpace(p) != "" {
		return p
	}
	sysRoot := strings.TrimSpace(os.Getenv("SystemRoot"))
	if sysRoot == "" {
		sysRoot = `C:\Windows`
	}
	progFiles := strings.TrimSpace(os.Getenv("ProgramFiles"))
	if progFiles == "" {
		progFiles = `C:\Program Files`
	}
	candidates := []string{
		filepath.Join(sysRoot, "System32", "nvidia-smi.exe"),
		filepath.Join(progFiles, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
	}
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && !info.IsDir() {
			return c
		}
	}
	return ""
}

func probeWindowsWMI(ctx context.Context, osVersion string) []GPUInfo {
	psExe := "powershell.exe"
	if p, err := exec.LookPath("powershell.exe"); err == nil && strings.TrimSpace(p) != "" {
		psExe = p
	}
	out, err := runProbeCommand(ctx, psExe, "-NoProfile", "-NonInteractive", "-Command", win32VideoPowerShellScript)
	if err != nil {
		return nil
	}
	return ParseWin32VideoJSON(out, osVersion)
}

func runProbeCommand(ctx context.Context, cmd string, args ...string) (string, error) {
	probeCtx, cancel := context.WithTimeout(ctx, windowsGPUProbeTimeout)
	defer cancel()

	var stdout bytes.Buffer
	err := task.RunProcess(probeCtx, task.ProcessSpec{
		Cmd:  cmd,
		Args: args,
	}, func(stream, line string) {
		if stream == "stdout" {
			stdout.WriteString(line)
			stdout.WriteByte('\n')
		}
	})
	if err != nil {
		return stdout.String(), err
	}
	return stdout.String(), nil
}

func parseNvidiaMemoryBytes(raw string) (uint64, bool) {
	s := strings.TrimSpace(raw)
	if s == "" || strings.EqualFold(s, "[N/A]") || strings.EqualFold(s, "[Not Supported]") {
		return 0, true
	}
	m := reNvidiaMemValue.FindStringSubmatch(s)
	if len(m) != 3 {
		return 0, true
	}
	val, err := strconv.ParseFloat(m[1], 64)
	if err != nil || val <= 0 {
		return 0, true
	}
	unit := strings.ToLower(m[2])
	var mult float64
	switch unit {
	case "", "mib", "mb":
		mult = 1024 * 1024
	case "gib", "gb":
		mult = 1024 * 1024 * 1024
	case "kib", "kb":
		mult = 1024
	case "b":
		mult = 1
	default:
		mult = 1024 * 1024
	}
	return uint64(val * mult), false
}

func resolveWMIVRAM(registryBytes, adapterRAM uint64) (bytes uint64, uncertain bool) {
	if registryBytes > 0 {
		return registryBytes, false
	}
	if adapterRAM == 0 || adapterRAM >= wmiAdapterRAMCapThreshold {
		return adapterRAM, true
	}
	return adapterRAM, false
}

func detectGPUVendor(name, pnpID, compat string) string {
	upperPNP := strings.ToUpper(pnpID)
	switch {
	case strings.Contains(upperPNP, "VEN_10DE"):
		return "nvidia"
	case strings.Contains(upperPNP, "VEN_1002"):
		return "amd"
	case strings.Contains(upperPNP, "VEN_8086"):
		return "intel"
	}

	combined := strings.ToLower(name + " " + compat)
	switch {
	case strings.Contains(combined, "nvidia"), strings.Contains(combined, "geforce"), strings.Contains(combined, "rtx"), strings.Contains(combined, "gtx"), strings.Contains(combined, "quadro"), strings.Contains(combined, "tesla"):
		return "nvidia"
	case strings.Contains(combined, "amd"), strings.Contains(combined, "radeon"), strings.Contains(combined, "ryzen"):
		return "amd"
	case strings.Contains(combined, "intel"), strings.Contains(combined, "arc"), strings.Contains(combined, "iris"), strings.Contains(combined, "uhd"):
		return "intel"
	case strings.Contains(combined, "apple"):
		return "apple"
	default:
		return "unknown"
	}
}

func inferAMDArchTag(name, pnpID string) string {
	upperPNP := strings.ToUpper(pnpID)
	switch {
	case strings.Contains(upperPNP, "DEV_73DF"):
		return "gfx1031"
	case strings.Contains(upperPNP, "DEV_73FF"):
		return "gfx1032"
	case strings.Contains(upperPNP, "DEV_73BF"), strings.Contains(upperPNP, "DEV_73A5"):
		return "gfx1030"
	case strings.Contains(upperPNP, "DEV_744C"):
		return "gfx1100"
	case strings.Contains(upperPNP, "DEV_747E"):
		return "gfx1101"
	case strings.Contains(upperPNP, "DEV_7480"):
		return "gfx1102"
	}

	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "6750 gre"), strings.Contains(lower, "6750 xt"), strings.Contains(lower, "6700 xt"):
		return "gfx1031"
	case strings.Contains(lower, "7900"):
		return "gfx1100"
	case strings.Contains(lower, "7800"), strings.Contains(lower, "7700"):
		return "gfx1101"
	case strings.Contains(lower, "7600"):
		return "gfx1102"
	case strings.Contains(lower, "9070"):
		return "gfx1201"
	case strings.Contains(lower, "9060"):
		return "gfx1200"
	default:
		return ""
	}
}

func isDiscreteGPU(vendor, name string) bool {
	switch vendor {
	case "nvidia":
		return true
	case "intel":
		return reIntelDiscreteArc.MatchString(name)
	case "amd":
		return reAMDDiscrete.MatchString(name)
	default:
		return false
	}
}

func classifyGPUProvider(gpu *GPUInfo, osVersion string) {
	switch gpu.Vendor {
	case "nvidia":
		gpu.RecommendedProvider = "cuda"
		gpu.ProviderNote = "NVIDIA 显卡支持 CUDA 训练（含 LoRA / DoRA / QLoRA）"
	case "amd":
		if IsOfficialWindowsROCmGPU(gpu.Name, gpu.ArchTag, osVersion) {
			gpu.RecommendedProvider = "rocm"
			gpu.ProviderNote = "命中 AMD 官方 Windows ROCm 支持列表，可使用 ROCm PyTorch 加速训练"
			return
		}
		gpu.RecommendedProvider = "directml"
		if !IsWindows11OrNewer(osVersion) {
			gpu.ProviderNote = "当前系统（Windows 10）或显卡不在 AMD 官方 Windows ROCm 支持列表内，已切换为 DirectML 轻量兜底（建议用于 0.5B–3B 小模型 LoRA；大训练建议使用 Ubuntu 双系统原生 ROCm）"
		} else {
			gpu.ProviderNote = "该 AMD 显卡型号不在官方 Windows ROCm 支持列表内，已切换为 DirectML 轻量兜底（建议用于 0.5B–3B 小模型 LoRA；大训练建议使用 Ubuntu 双系统原生 ROCm）"
		}
	case "intel":
		if strings.Contains(strings.ToLower(gpu.Name), "arc") || strings.Contains(strings.ToLower(gpu.Name), "core ultra") {
			gpu.RecommendedProvider = "xpu"
			gpu.ProviderNote = "Intel Arc / Core Ultra 显卡支持 XPU 训练（LoRA 默认开启，QLoRA 为实验性选项）"
		} else {
			gpu.RecommendedProvider = "cpu"
			gpu.ProviderNote = "检测到 Intel 集成核显，不适合直接用于大模型训练，默认推荐 CPU 验证流程"
		}
	case "apple":
		gpu.RecommendedProvider = "mlx"
		gpu.ProviderNote = "Apple Silicon 统一内存设备，使用 MLX 后端"
	default:
		gpu.RecommendedProvider = "cpu"
		gpu.ProviderNote = "未识别为受支持的独立显卡，默认使用 CPU 模式"
	}
}

func gpuPriorityScore(g GPUInfo) int {
	switch {
	case g.Vendor == "nvidia" && g.IsDiscrete:
		return 6
	case g.RecommendedProvider == "cuda":
		return 6
	case g.Vendor == "amd" && g.RecommendedProvider == "rocm":
		return 5
	case g.Vendor == "intel" && g.IsDiscrete && g.RecommendedProvider == "xpu":
		return 4
	case g.Vendor == "amd" && g.IsDiscrete && g.RecommendedProvider == "directml":
		return 3
	case g.RecommendedProvider == "xpu", g.RecommendedProvider == "directml":
		return 2
	case g.Vendor == "apple", g.RecommendedProvider == "mlx":
		return 1
	default:
		return 0
	}
}

func matchesPreferredProvider(g GPUInfo, pref string) bool {
	if pref == "rocm" {
		return g.Vendor == "amd" && g.RecommendedProvider == "rocm"
	}
	if g.RecommendedProvider == pref {
		return true
	}
	switch pref {
	case "cuda":
		return g.Vendor == "nvidia"
	case "xpu":
		return g.Vendor == "intel"
	case "directml":
		return g.Vendor == "amd" || g.Vendor == "nvidia" || g.Vendor == "intel"
	default:
		return false
	}
}

func isBetterGPU(cand, cur GPUInfo, pref string) bool {
	if pref != "" {
		candExact := cand.RecommendedProvider == pref
		curExact := cur.RecommendedProvider == pref
		if candExact != curExact {
			return candExact
		}
	} else {
		candScore := gpuPriorityScore(cand)
		curScore := gpuPriorityScore(cur)
		if candScore != curScore {
			return candScore > curScore
		}
	}
	if cand.IsDiscrete != cur.IsDiscrete {
		return cand.IsDiscrete
	}
	if cand.VRAMBytes != cur.VRAMBytes {
		return cand.VRAMBytes > cur.VRAMBytes
	}
	return cand.Index < cur.Index
}

func normalizeGPUName(name string) string {
	s := strings.ToLower(strings.TrimSpace(name))
	s = reNormStrip.ReplaceAllString(s, " ")
	s = strings.ReplaceAll(s, "-", " ")
	s = reMultiSpace.ReplaceAllString(s, " ")
	return strings.TrimSpace(s)
}

func bytesToRoundedGB(b uint64) float64 {
	return math.Round((float64(b)/gibBytes)*100) / 100
}
