package env

import (
	"math"
	"strings"
	"testing"
)

func TestParseNvidiaSMI(t *testing.T) {
	const gib = uint64(1024 * 1024 * 1024)

	t.Run("banner with CUDA version and CSV output", func(t *testing.T) {
		raw := `+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 560.94                 Driver Version: 560.94         CUDA Version: 12.6     |
+-----------------------------------------+------------------------+----------------------+
0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 560.94
`
		gpus := ParseNvidiaSMI(raw)
		if len(gpus) != 1 {
			t.Fatalf("len(gpus) = %d, want 1 (%+v)", len(gpus), gpus)
		}
		g := gpus[0]
		if g.Index != 0 {
			t.Fatalf("Index = %d, want 0", g.Index)
		}
		if g.Name != "NVIDIA GeForce RTX 4060 Laptop GPU" {
			t.Fatalf("Name = %q", g.Name)
		}
		if g.Vendor != "nvidia" {
			t.Fatalf("Vendor = %q, want nvidia", g.Vendor)
		}
		if !g.IsDiscrete {
			t.Fatalf("expected IsDiscrete=true")
		}
		if g.RecommendedProvider != "cuda" {
			t.Fatalf("RecommendedProvider = %q, want cuda", g.RecommendedProvider)
		}
		if g.VRAMBytes <= 7*gib {
			t.Fatalf("VRAMBytes = %d, want > %d", g.VRAMBytes, 7*gib)
		}
		if g.VRAMUncertain {
			t.Fatalf("expected VRAMUncertain=false for nvidia-smi output")
		}
		if g.DriverVersion != "560.94" {
			t.Fatalf("DriverVersion = %q, want 560.94", g.DriverVersion)
		}
		if g.CUDAVersion != "12.6" {
			t.Fatalf("CUDAVersion = %q, want 12.6", g.CUDAVersion)
		}
	})

	t.Run("CSV with MiB units and 5th CUDA column", func(t *testing.T) {
		raw := "index, name, memory.total [MiB], driver_version, cuda_version\n0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 561.09, 12.6\n"
		gpus := ParseNvidiaSMI(raw)
		if len(gpus) != 1 {
			t.Fatalf("len(gpus) = %d, want 1", len(gpus))
		}
		if gpus[0].VRAMBytes <= 7*gib || gpus[0].CUDAVersion != "12.6" || gpus[0].DriverVersion != "561.09" {
			t.Fatalf("unexpected parsed GPU: %+v", gpus[0])
		}
	})
}

func TestParseWin32VideoJSON_RX6750GRE_Win10(t *testing.T) {
	t.Run("registry VRAM resolves 32-bit AdapterRAM cap", func(t *testing.T) {
		raw := `{
  "Name": "AMD Radeon RX 6750 GRE 12GB",
  "AdapterRAM": 4293918720,
  "RegistryVRAMBytes": 12884901888,
  "DriverVersion": "32.0.12019.1028",
  "PNPDeviceID": "PCI\\VEN_1002&DEV_73DF&SUBSYS_00000000&REV_C1\\6&1234&0&00080009"
}`
		gpus := ParseWin32VideoJSON(raw, "Windows 10.0.19045")
		if len(gpus) != 1 {
			t.Fatalf("len(gpus) = %d, want 1", len(gpus))
		}
		g := gpus[0]
		if g.Vendor != "amd" {
			t.Fatalf("Vendor = %q, want amd", g.Vendor)
		}
		if !g.IsDiscrete {
			t.Fatalf("expected IsDiscrete=true for RX 6750 GRE")
		}
		if g.ArchTag != "gfx1031" {
			t.Fatalf("ArchTag = %q, want gfx1031", g.ArchTag)
		}
		if math.Abs(g.VRAMGB-12.0) > 0.05 {
			t.Fatalf("VRAMGB = %.2f, want ~12.0", g.VRAMGB)
		}
		if g.VRAMUncertain {
			t.Fatalf("expected VRAMUncertain=false when RegistryVRAMBytes is present")
		}
		if g.RecommendedProvider != "directml" {
			t.Fatalf("RecommendedProvider = %q, want directml", g.RecommendedProvider)
		}
		for _, kw := range []string{"DirectML", "0.5B–3B", "Ubuntu", "ROCm"} {
			if !strings.Contains(g.ProviderNote, kw) {
				t.Fatalf("ProviderNote %q missing %q", g.ProviderNote, kw)
			}
		}
	})

	t.Run("only capped AdapterRAM sets VRAMUncertain", func(t *testing.T) {
		raw := `[{
  "Name": "AMD Radeon RX 6750 GRE 12GB",
  "AdapterRAM": 4293918720,
  "DriverVersion": "32.0.12019.1028",
  "PNPDeviceID": "PCI\\VEN_1002&DEV_73DF&SUBSYS_00000000&REV_C1\\6&1234&0&00080009"
}]`
		gpus := ParseWin32VideoJSON(raw, "Windows 10.0.19045")
		if len(gpus) != 1 {
			t.Fatalf("len(gpus) = %d, want 1", len(gpus))
		}
		g := gpus[0]
		if !g.VRAMUncertain {
			t.Fatalf("expected VRAMUncertain=true when only capped ~4 GiB AdapterRAM is present, got %+v", g)
		}
		if g.RecommendedProvider != "directml" {
			t.Fatalf("RecommendedProvider = %q, want directml", g.RecommendedProvider)
		}
		for _, kw := range []string{"DirectML", "0.5B–3B", "Ubuntu", "ROCm"} {
			if !strings.Contains(g.ProviderNote, kw) {
				t.Fatalf("ProviderNote %q missing %q", g.ProviderNote, kw)
			}
		}
	})

	t.Run("exact uint32 max AdapterRAM sets VRAMUncertain", func(t *testing.T) {
		raw := `{
  "Name": "NVIDIA GeForce RTX 3080",
  "AdapterRAM": 4294967295,
  "PNPDeviceID": "PCI\\VEN_10DE&DEV_2206"
}`
		gpus := ParseWin32VideoJSON(raw, "10.0.26100")
		if len(gpus) != 1 {
			t.Fatalf("len(gpus) = %d, want 1", len(gpus))
		}
		if !gpus[0].VRAMUncertain {
			t.Fatalf("expected VRAMUncertain=true for uint32 max AdapterRAM")
		}
	})
}

func TestIsWindows11OrNewer(t *testing.T) {
	cases := []struct {
		version string
		want    bool
	}{
		{"10.0.19045", false},
		{"Windows 10.0.19045", false},
		{"10.0.21999", false},
		{"10.0.22000", true},
		{"10.0.22631", true},
		{"10.0.26100", true},
		{"Microsoft Windows 11 Pro 10.0.26100.2894", true},
		{"", false},
		{"unknown", false},
	}
	for _, tc := range cases {
		if got := IsWindows11OrNewer(tc.version); got != tc.want {
			t.Errorf("IsWindows11OrNewer(%q) = %v, want %v", tc.version, got, tc.want)
		}
	}
}

func TestIsOfficialWindowsROCmGPU(t *testing.T) {
	cases := []struct {
		name      string
		archTag   string
		osVersion string
		want      bool
	}{
		{"AMD Radeon RX 7900 XTX", "gfx1100", "10.0.26100", true},
		{"AMD Radeon RX 7900 XTX", "", "10.0.26100", true},
		{"AMD Radeon RX 7900 XTX", "gfx1100", "10.0.19045", false},
		{"AMD Radeon RX 6750 GRE 12GB", "gfx1031", "10.0.26100", false},
		{"AMD Radeon RX 9070 XT", "gfx1201", "10.0.26100", true},
		{"AMD Ryzen AI Max+ 395 w/ Radeon 8060S", "", "10.0.26100", true},
		{"AMD Radeon(TM) Graphics", "", "10.0.26100", false},
		{"AMD Radeon RX 7900 XTX", "gfx1031", "10.0.26100", false},
	}
	for _, tc := range cases {
		got := IsOfficialWindowsROCmGPU(tc.name, tc.archTag, tc.osVersion)
		if got != tc.want {
			t.Errorf("IsOfficialWindowsROCmGPU(%q, %q, %q) = %v, want %v", tc.name, tc.archTag, tc.osVersion, got, tc.want)
		}
	}
}

func TestMergeGPUCandidates(t *testing.T) {
	const gib = uint64(1024 * 1024 * 1024)
	wmi := ParseWin32VideoJSON(`[
  {"Name": "Intel(R) UHD Graphics", "AdapterRAM": 1073741824, "PNPDeviceID": "PCI\\VEN_8086&DEV_A7A0"},
  {"Name": "NVIDIA GeForce RTX 4060 Laptop GPU", "AdapterRAM": 4293918720, "DriverVersion": "32.0.15.6094", "PNPDeviceID": "PCI\\VEN_10DE&DEV_28E0"}
]`, "10.0.26100")
	nvsmi := ParseNvidiaSMI(`| NVIDIA-SMI 560.94 Driver Version: 560.94 CUDA Version: 12.6 |
0, NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 560.94
`)
	merged := MergeGPUCandidates(nvsmi, wmi, "10.0.26100")
	if len(merged) != 2 {
		t.Fatalf("len(merged) = %d, want 2 (%+v)", len(merged), merged)
	}
	nv := merged[1]
	if nv.VRAMBytes <= 7*gib || nv.VRAMUncertain {
		t.Fatalf("expected merged NVIDIA GPU to have accurate VRAM and VRAMUncertain=false, got %+v", nv)
	}
	if nv.CUDAVersion != "12.6" || nv.DriverVersion != "560.94" {
		t.Fatalf("expected CUDA/driver merged from nvidia-smi, got %+v", nv)
	}
	if merged[0].Index != 0 || merged[1].Index != 1 {
		t.Fatalf("expected sequential indices, got %d, %d", merged[0].Index, merged[1].Index)
	}
}

func TestMergeGPUCandidates_ExactMatchAndDriverPlaceholder(t *testing.T) {
	const gib = uint64(1024 * 1024 * 1024)
	wmi := []GPUInfo{
		{Index: 0, Name: "NVIDIA GeForce RTX 4070 Ti", Vendor: "nvidia", DriverVersion: "32.0.15.6094", VRAMBytes: 12 * gib, VRAMGB: 12},
		{Index: 1, Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", DriverVersion: "32.0.15.6080", VRAMBytes: 4 * gib, VRAMGB: 4, VRAMUncertain: true},
	}
	nvsmi := []GPUInfo{
		{Index: 0, Name: "NVIDIA GeForce RTX 4070", Vendor: "nvidia", DriverVersion: "[N/A]", VRAMBytes: 12 * gib, VRAMGB: 12, CUDAVersion: "12.6"},
		{Index: 1, Name: "NVIDIA GeForce RTX 4070 Ti", Vendor: "nvidia", DriverVersion: "[Not Supported]", VRAMBytes: 12 * gib, VRAMGB: 12, CUDAVersion: "12.6"},
	}
	merged := MergeGPUCandidates(nvsmi, wmi, "10.0.26100")
	if len(merged) != 2 {
		t.Fatalf("len(merged) = %d, want 2 (%+v)", len(merged), merged)
	}
	// 精确匹配：RTX 4070（index 1）应更新显存并保留原有 WMI 驱动版本。
	if merged[1].VRAMUncertain || merged[1].VRAMGB != 12 {
		t.Fatalf("expected RTX 4070 to be matched exactly and updated, got %+v", merged[1])
	}
	if merged[0].DriverVersion != "32.0.15.6094" {
		t.Fatalf("placeholder [Not Supported] overwrote WMI driver: %q", merged[0].DriverVersion)
	}
	if merged[1].DriverVersion != "32.0.15.6080" {
		t.Fatalf("placeholder [N/A] overwrote WMI driver: %q", merged[1].DriverVersion)
	}
}

func TestSelectGPUAndProvider_HybridLaptop(t *testing.T) {
	const gib = uint64(1024 * 1024 * 1024)

	t.Run("Intel UHD iGPU + RTX 4060 selects RTX 4060 cuda", func(t *testing.T) {
		gpus := []GPUInfo{
			{Index: 0, Name: "Intel(R) UHD Graphics", Vendor: "intel", VRAMBytes: 1 * gib, IsDiscrete: false, RecommendedProvider: "cpu"},
			{Index: 1, Name: "NVIDIA GeForce RTX 4060 Laptop GPU", Vendor: "nvidia", VRAMBytes: 8 * gib, IsDiscrete: true, RecommendedProvider: "cuda"},
		}
		sel, provider := SelectGPUAndProvider(gpus, "", -1)
		if sel == nil || sel.Name != "NVIDIA GeForce RTX 4060 Laptop GPU" || provider != "cuda" {
			t.Fatalf("got (%+v, %q), want RTX 4060 / cuda", sel, provider)
		}
	})

	t.Run("AMD iGPU + Intel Arc A770 selects Arc A770 xpu", func(t *testing.T) {
		gpus := []GPUInfo{
			{Index: 0, Name: "AMD Radeon(TM) Graphics", Vendor: "amd", VRAMBytes: 512 * 1024 * 1024, IsDiscrete: false, RecommendedProvider: "directml"},
			{Index: 1, Name: "Intel(R) Arc(TM) A770 Graphics", Vendor: "intel", VRAMBytes: 16 * gib, IsDiscrete: true, RecommendedProvider: "xpu"},
		}
		sel, provider := SelectGPUAndProvider(gpus, "", -1)
		if sel == nil || sel.Name != "Intel(R) Arc(TM) A770 Graphics" || provider != "xpu" {
			t.Fatalf("got (%+v, %q), want Arc A770 / xpu", sel, provider)
		}
	})

	t.Run("preferredIndex overrides auto selection", func(t *testing.T) {
		gpus := []GPUInfo{
			{Index: 0, Name: "AMD Radeon(TM) Graphics", Vendor: "amd", IsDiscrete: false, RecommendedProvider: "directml"},
			{Index: 1, Name: "NVIDIA GeForce RTX 4060 Laptop GPU", Vendor: "nvidia", IsDiscrete: true, RecommendedProvider: "cuda"},
		}
		sel, provider := SelectGPUAndProvider(gpus, "", 0)
		if sel == nil || sel.Index != 0 || provider != "directml" {
			t.Fatalf("got (%+v, %q), want index 0 / directml", sel, provider)
		}
	})

	t.Run("manual rocm override prefers whitelisted AMD GPU when available", func(t *testing.T) {
		gpus := []GPUInfo{
			{Index: 0, Name: "AMD Radeon RX 6750 GRE 12GB", Vendor: "amd", ArchTag: "gfx1031", VRAMBytes: 12 * gib, IsDiscrete: true, RecommendedProvider: "directml"},
			{Index: 1, Name: "AMD Radeon RX 7900 XTX", Vendor: "amd", ArchTag: "gfx1100", VRAMBytes: 24 * gib, IsDiscrete: true, RecommendedProvider: "rocm"},
		}
		sel, provider := SelectGPUAndProvider(gpus, "rocm", -1)
		if sel == nil || sel.Name != "AMD Radeon RX 7900 XTX" || provider != "rocm" {
			t.Fatalf("got (%+v, %q), want RX 7900 XTX / rocm", sel, provider)
		}
		caps := BuildCapabilities("windows", provider, false, sel)
		joined := strings.Join(caps.Warnings, "\n")
		if strings.Contains(joined, "不在 AMD 官方 Windows ROCm 支持白名单内") {
			t.Fatalf("unexpected non-whitelisted warning for RX 7900 XTX: %v", caps.Warnings)
		}
	})

	t.Run("manual rocm override on Win10 RX 6750 GRE warns outside whitelist", func(t *testing.T) {
		gpus := ParseWin32VideoJSON(`{
  "Name": "AMD Radeon RX 6750 GRE 12GB",
  "AdapterRAM": 4293918720,
  "RegistryVRAMBytes": 12884901888,
  "PNPDeviceID": "PCI\\VEN_1002&DEV_73DF"
}`, "Windows 10.0.19045")
		for _, prefIdx := range []int{-1, 0} {
			sel, provider := SelectGPUAndProvider(gpus, "rocm", prefIdx)
			if sel == nil || sel.Name != "AMD Radeon RX 6750 GRE 12GB" || provider != "rocm" {
				t.Fatalf("prefIdx=%d: got (%+v, %q), want RX 6750 GRE / rocm", prefIdx, sel, provider)
			}
			caps := BuildCapabilities("windows", provider, false, sel)
			joined := strings.Join(caps.Warnings, "\n")
			for _, kw := range []string{"不在 AMD 官方 Windows ROCm 支持白名单内", "DirectML", "Ubuntu 原生 ROCm"} {
				if !strings.Contains(joined, kw) {
					t.Fatalf("prefIdx=%d: warnings %v missing %q", prefIdx, caps.Warnings, kw)
				}
			}
		}
	})
}

func TestBuildCapabilitiesMatrix(t *testing.T) {
	cases := []struct {
		name         string
		goos         string
		provider     string
		experimental bool
		selected     *GPUInfo
		wantBackend  string
		wantLoRA     bool
		wantDoRA     bool
		wantQLoRA    bool
		wantQLoRAExp bool
		wantBF16     bool
		wantFP16     bool
		wantConvMLX  bool
		wantNatGGUF  bool
		wantMaxB     float64
		wantDiskGB   float64
	}{
		{
			name:        "mlx",
			goos:        "darwin",
			provider:    "mlx",
			wantBackend: "mlx",
			wantLoRA:    true, wantDoRA: true, wantQLoRA: true, wantQLoRAExp: false,
			wantBF16: true, wantFP16: true, wantConvMLX: true, wantNatGGUF: true,
			wantDiskGB: 2,
		},
		{
			name:        "cuda",
			goos:        "windows",
			provider:    "cuda",
			wantBackend: "torch",
			wantLoRA:    true, wantDoRA: true, wantQLoRA: true, wantQLoRAExp: false,
			wantBF16: true, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantDiskGB: 6,
		},
		{
			name:        "xpu default",
			goos:        "windows",
			provider:    "xpu",
			wantBackend: "torch",
			wantLoRA:    true, wantDoRA: false, wantQLoRA: false, wantQLoRAExp: true,
			wantBF16: true, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantDiskGB: 5,
		},
		{
			name:         "xpu experimental qlora",
			goos:         "windows",
			provider:     "xpu",
			experimental: true,
			wantBackend:  "torch",
			wantLoRA:     true, wantDoRA: false, wantQLoRA: true, wantQLoRAExp: true,
			wantBF16: true, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantDiskGB: 5,
		},
		{
			name:        "rocm default",
			goos:        "windows",
			provider:    "rocm",
			wantBackend: "torch",
			wantLoRA:    true, wantDoRA: false, wantQLoRA: false, wantQLoRAExp: true,
			wantBF16: true, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantDiskGB: 8,
		},
		{
			name:         "rocm experimental qlora",
			goos:         "windows",
			provider:     "rocm",
			experimental: true,
			wantBackend:  "torch",
			wantLoRA:     true, wantDoRA: false, wantQLoRA: true, wantQLoRAExp: true,
			wantBF16: true, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantDiskGB: 8,
		},
		{
			name:        "directml",
			goos:        "windows",
			provider:    "directml",
			wantBackend: "torch",
			wantLoRA:    true, wantDoRA: false, wantQLoRA: false, wantQLoRAExp: false,
			wantBF16: false, wantFP16: true, wantConvMLX: false, wantNatGGUF: false,
			wantMaxB:   3,
			wantDiskGB: 3,
		},
		{
			name:        "cpu",
			goos:        "windows",
			provider:    "cpu",
			wantBackend: "torch",
			wantLoRA:    true, wantDoRA: false, wantQLoRA: false, wantQLoRAExp: false,
			wantBF16: false, wantFP16: false, wantConvMLX: false, wantNatGGUF: false,
			wantMaxB:   1.5,
			wantDiskGB: 2,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := BuildCapabilities(tc.goos, tc.provider, tc.experimental, tc.selected)
			if got.Backend != tc.wantBackend || got.Provider != tc.provider {
				t.Fatalf("backend/provider = (%q, %q), want (%q, %q)", got.Backend, got.Provider, tc.wantBackend, tc.provider)
			}
			if got.SupportsLoRA != tc.wantLoRA ||
				got.SupportsDoRA != tc.wantDoRA ||
				got.SupportsQLoRA != tc.wantQLoRA ||
				got.QLoRAExperimental != tc.wantQLoRAExp ||
				got.SupportsBF16 != tc.wantBF16 ||
				got.SupportsFP16 != tc.wantFP16 ||
				got.SupportsConvertMLX != tc.wantConvMLX ||
				got.SupportsNativeGGUF != tc.wantNatGGUF {
				t.Fatalf("capability flags mismatch: %+v", got)
			}
			if got.MaxRecommendedB != tc.wantMaxB {
				t.Fatalf("MaxRecommendedB = %v, want %v", got.MaxRecommendedB, tc.wantMaxB)
			}
			if got.RequiredFreeDiskGB != tc.wantDiskGB {
				t.Fatalf("RequiredFreeDiskGB = %v, want %v", got.RequiredFreeDiskGB, tc.wantDiskGB)
			}
			if got.InstallSizeHintGB == "" {
				t.Fatalf("InstallSizeHintGB must not be empty")
			}
		})
	}

	t.Run("VRAMUncertain appends warning", func(t *testing.T) {
		zero := BuildCapabilities("windows", "directml", false, &GPUInfo{
			Name:          "AMD Radeon RX 6750 GRE 12GB",
			VRAMBytes:     0,
			VRAMUncertain: true,
		})
		joinedZero := strings.Join(zero.Warnings, "\n")
		if !strings.Contains(joinedZero, "显存") || strings.Contains(joinedZero, "4 GiB") {
			t.Fatalf("expected zero-VRAM warning without 4 GiB claim, got %v", zero.Warnings)
		}

		capped := BuildCapabilities("windows", "directml", false, &GPUInfo{
			Name:          "AMD Radeon RX 6750 GRE 12GB",
			VRAMBytes:     4 * 1024 * 1024 * 1024,
			VRAMUncertain: true,
		})
		joinedCapped := strings.Join(capped.Warnings, "\n")
		if !strings.Contains(joinedCapped, "4 GiB") {
			t.Fatalf("expected capped-VRAM warning mentioning 4 GiB, got %v", capped.Warnings)
		}
	})

	t.Run("windows rocm with nil selected warns outside whitelist", func(t *testing.T) {
		got := BuildCapabilities("windows", "rocm", false, nil)
		joined := strings.Join(got.Warnings, "\n")
		if !strings.Contains(joined, "不在 AMD 官方 Windows ROCm 支持白名单内") {
			t.Fatalf("expected non-whitelisted ROCm warning for nil selected GPU, got %v", got.Warnings)
		}
	})
}
