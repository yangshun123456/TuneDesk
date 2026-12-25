# Windows Cross-Platform Compatibility (Approach A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `windows/amd64` support to MLX Workbench (NVIDIA CUDA full support, Intel XPU LoRA, AMD official Windows ROCm + `torch-directml` fallback for RX 6750 GRE/Win10, plus `llama-server.exe`/Python chat and NSIS installer packaging) while keeping existing macOS `darwin/arm64` `mlx-lm` behavior 100% unchanged.

**Architecture:** Keep the existing Wails v2 + Go (`modernc.org/sqlite`, pure Go, `CGO_ENABLED=0`) + Vue 3 + `uv` shell, isolate OS primitives behind `//go:build` files (`config`, `task`, `sysmon`, `env`, `errorsx`), and introduce a pluggable `backend` (`mlx` | `torch`) + `provider` (`mlx` | `cuda` | `xpu` | `rocm` | `directml` | `cpu`) layer. Windows uses lightweight embedded `python/torch_*.py` scripts emitting structured JSON line events, reuses `runtime/torch-venv` for GGUF export (with pinned `convert_hf_to_gguf.py` download), and routes chat to `llama-server.exe` when given a `.gguf` path or to `torch_server_helper.py` for HF directory models/LoRA adapters.

**Tech Stack:** Go 1.27 (`CGO_ENABLED=0`, `modernc.org/sqlite`), Wails v2.17.1, NSIS (`makensis v3.13`), Python 3.12 (`uv` / `uv.exe`), PyTorch (`cuda` / `xpu` / `rocm` / `torch-directml` / `cpu`), `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `llama.cpp` (`llama-quantize.exe`, `llama-server.exe`, `convert_hf_to_gguf.py`), Vue 3 + TypeScript + Pinia + Vite.

**Spec:** [2026-12-25-windows-compat-design.md](file:///Users/yangshun/WebstormProjects/xianyu-ruanjian/mlx-lm客户端/docs/superpowers/specs/2026-12-25-windows-compat-design.md)

## Global Constraints

- Keep `CGO_ENABLED=0`; add **zero** new Go module dependencies (`golang.org/x/sys` is already indirect in `go.mod`, or call Win32 DLLs via `syscall.NewLazyDLL`).
- macOS (`darwin/arm64`) paths (`~/Library/Application Support/MLXWorkbench/`), `mlx-venv`, `gguf-venv`, `kb-venv`, `mlx-community/*-4bit` presets, `mlx_lm` training/fuse/convert/server, and existing macOS tests must have zero regression.
- Windows runtime & metadata root must be `%LOCALAPPDATA%\MLXWorkbench` (not roaming `%APPDATA%`); Hugging Face cache defaults to `$HF_HOME/hub` if set else `%USERPROFILE%\.cache\huggingface\hub`.
- Never pass `--index-url https://pypi.tuna.tsinghua.edu.cn/simple` for the `torch` package install step; GPU `torch` wheels must come from the provider's dedicated index URL (or user-overridden `PyTorchIndexURL`), followed by a second step installing HF packages with a `torch` version constraint so `pip`/`uv` never replaces GPU `torch` with CPU `torch`.
- Never surface `directml` or RX 6000 / Win10 AMD GPUs as supporting 7B QLoRA or official Windows ROCm; conservative AMD ROCm whitelist requires Windows 11 AND explicit supported model match (RX 6750 GRE / `gfx1031` and all Win10 machines route to `directml`).
- Keep `models` table strictly for directory-based models (`config.json` + `*.safetensors`); `.gguf` chat uses `ServerConfig.GGUFPath` (mutually exclusive with `ModelID`), rejects non-empty `AdapterID` on `.gguf`, and never falls back to `torch_server_helper.py` for `.gguf` when `llama-server.exe` is missing.
- Windows manual stop uses existing `ctx` cancellation + Job Object `TerminateJobObject` (with `taskkill /T /F /PID <pid>` fallback), preserving the latest `save_every` checkpoint — do NOT refactor `internal/task` to add a stdin pipe.
- Windows NSIS build uses `CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean` and bundles only `uv.exe` + `THIRD_PARTY_NOTICES.md` + `README.md` (no PyTorch wheels in installer).
- Do not modify `scripts/package-dmg.sh`.
- All user-facing error messages, UI labels, and comments follow existing Simplified Chinese conventions in this repo.

## Review Focus

1. **Windows `AdapterRAM` 32-bit overflow & hybrid laptop GPUs:** `Win32_VideoController.AdapterRAM` caps at `4294967295` (4 GiB) on 8 GB / 12 GB GPUs (including RX 6750 GRE 12GB!); GPU detection must prefer `nvidia-smi` or registry `HardwareInformation.qwMemorySize` over `AdapterRAM` and flag `VRAMUncertain=true` if capped at ~4 GiB without a 64-bit source. Test pinned in Task 3.
2. **Case-insensitive Windows paths & UNC/drive roots in `IsProtectedPath` / `IsSameOrAncestor`:** Deleting `c:\windows` or `C:\` or an ancestor of `%LOCALAPPDATA%\MLXWorkbench` with mismatched casing (`c:\users\foo` vs `C:\Users\Foo`) must be blocked. Test pinned in Task 1.
3. **Second `uv pip install` step accidentally downgrading/replacing GPU `torch`:** When installing `transformers`/`peft`/`trl` from Tsinghua mirror after installing `torch+cu124` or `torch-directml`, a constraints file pinning the exact installed `torch` version (and omitting `torch` from conflicting upgrades) must be generated and passed via `-c`. Test pinned in Task 5.
4. **Corrupted/non-JSON noise lines mixed with JSON events from `torch_train_helper.py`:** Hugging Face progress bars, warnings, or DirectML driver notices on stdout must be logged cleanly without crashing metric parsing or discarding real `{"event":"metric",...}` events. Test pinned in Task 7.
5. **Switching GPU provider after `torch-venv` is already installed (e.g., `cpu` → `cuda` or `directml` → `rocm`):** `env.Detect` must read `runtime/torch-venv/provider_state.json`, compare against the selected provider, and mark `runtime_venv_ready=false` (with a clear mismatch hint) rather than silently running the wrong wheel backend. Test pinned in Task 4.

---

### Task 1: Cross-Platform `config` (`paths`, `keychain_windows`, `settings`)

**Files:**
- Modify: `internal/config/paths.go`
- Create: `internal/config/paths_darwin.go`
- Create: `internal/config/paths_windows.go`
- Create: `internal/config/paths_other.go`
- Modify: `internal/config/keychain.go`
- Create: `internal/config/keychain_darwin.go`
- Create: `internal/config/keychain_windows.go`
- Create: `internal/config/keychain_other.go`
- Modify: `internal/config/settings.go`
- Test: `internal/config/paths_platform_test.go`, `internal/config/settings_test.go`

**Interfaces:**
- Consumes: existing `config.Paths`, `config.KeychainBackend`, `config.TokenStore`, `config.Settings`.
- Produces:
  - `Paths.TorchVenvDir string` (`json:"torch_venv_dir"`)
  - `Paths.GGUFToolsDir string` (`json:"gguf_tools_dir"`)
  - `PathsForPlatform(goos, home, localAppData, hfHome string) Paths` (exported for deterministic cross-platform unit tests on macOS)
  - `IsProtectedPathForOS(goos, target string, extraPaths ...string) bool` and `IsSameOrAncestorForOS(goos, candidate, target string) bool`
  - `newDefaultKeychainBackend() KeychainBackend` (implemented per build tag)
  - `Settings` new fields:
    - `PreferredProvider string` (`json:"preferred_provider"`) — `""` (auto) | `"cuda"` | `"xpu"` | `"rocm"` | `"directml"` | `"cpu"`
    - `PreferredGPUIndex int` (`json:"preferred_gpu_index"`) — `-1` = auto
    - `ExperimentalQLoRA bool` (`json:"experimental_qlora"`) — default `false`
    - `PyTorchIndexURL string` (`json:"pytorch_index_url"`) — optional http/https override URL

- [ ] **Step 1: Write failing tests**
  In `internal/config/paths_platform_test.go` and `internal/config/settings_test.go`:
  - `TestPathsForPlatformWindows`: assert `AppSupportDir == C:\Users\demo\AppData\Local\MLXWorkbench`, `TorchVenvDir == ...\runtime\torch-venv`, `GGUFToolsDir == ...\runtime\gguf-tools`, `DefaultHFCacheDir` respects non-empty `hfHome` (`<hfHome>\hub`) and defaults to `%USERPROFILE%\.cache\huggingface\hub`.
  - `TestPathsForPlatformDarwin`: assert existing `~/Library/Application Support/MLXWorkbench` values unchanged, `TorchVenvDir` and `GGUFToolsDir` sit under `runtime/`.
  - `TestIsProtectedPathWindowsCaseInsensitive` (Review Focus #2): verify `c:\`, `C:\Windows`, `c:\program files`, `c:\users\demo`, and parent of `AppSupportDir` return `true` while `C:\Users\demo\models\qwen` returns `false`.
  - `TestIsSameOrAncestorWindows`: verify `IsSameOrAncestorForOS("windows", `C:\Users\Demo`, `c:\users\demo\app`)` is `true` and `C:\a` vs `C:\ab` is `false`.
  - `TestSettingsWindowsFieldsValidation`: verify default `PreferredGPUIndex == -1`, `PreferredProvider == ""`, `ExperimentalQLoRA == false`; invalid `PreferredProvider` (e.g. `"tpu"`) or invalid `PyTorchIndexURL` (e.g. `"ftp://x"`) returns error; valid values round-trip cleanly.
  - `TestSettingsLegacyJSONDefaults`: unmarshal legacy settings JSON missing new fields and assert `PreferredGPUIndex == -1` (not `0`! Use pointer or explicit sentinel normalization carefully so old `settings.json` stays auto-select rather than pinning GPU 0!).

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/config/... -v`
  Expected: FAIL (undefined functions/fields).

- [ ] **Step 3: Implement `paths*.go`, `keychain*.go`, and `settings.go` updates**
  - In `paths.go`: add `TorchVenvDir`, `GGUFToolsDir` (do NOT pre-create `torch-venv` or `gguf-tools` in `EnsureDirs` — wait, `EnsureDirs` only ensures `RuntimeDir`). Delegate `ResolvePaths` to build-tagged `resolvePaths()`, and keep `PathsForHome(home)` delegating to `PathsForPlatform(runtime.GOOS, home, "", os.Getenv("HF_HOME"))` so existing Darwin tests stay green.
  - In `paths_darwin.go`, `paths_windows.go`, `paths_other.go`: resolve OS-specific `localAppData` (`os.Getenv("LOCALAPPDATA")`, falling back to `filepath.Join(home, "AppData", "Local")`) and `HF_HOME`. Note: handle path separator logic in `IsSameOrAncestorForOS` / `IsProtectedPathForOS` cleanly for `"windows"` even when tests execute on macOS (`strings.ReplaceAll(..., "\\", "/")` + `strings.ToLower`).
  - Move `macOSKeychainBackend` into `keychain_darwin.go`; add `keychain_windows.go` calling `advapi32.dll` (`CredReadW`, `CredWriteW`, `CredDeleteW`) via `syscall.NewLazyDLL("advapi32.dll")` with `CRED_TYPE_GENERIC` (target `service + ":" + account`), returning `ErrTokenNotFound` on `ERROR_NOT_FOUND` (1168), and add `keychain_other.go` returning `nil` (falls back to `0600` file).
  - In `settings.go`: add the 4 new fields; note that `json.Unmarshal` leaves omitted `int` fields as `0`, so use a custom `PreferredGPUIndex *int` unmarshal helper or default `PreferredGPUIndex` in a raw struct decode when absent so legacy `settings.json` without `"preferred_gpu_index"` loads as `-1` while explicit `0` stays `0`! Validate `PreferredProvider` ∈ `{"", "cuda", "xpu", "rocm", "directml", "cpu"}` and `PyTorchIndexURL` (empty or valid http/https URL).

- [ ] **Step 4: Run tests to verify pass + Windows compile check**
  Run: `go test -race ./internal/config/... -v && GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null ./internal/config`
  Expected: PASS and exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/config/
  git commit -m "feat(config): add Windows paths, Credential Manager backend, and provider settings"
  ```

---

### Task 2: Cross-Platform `internal/task` Process Tree & `internal/errorsx` Platform Rules

**Files:**
- Modify: `internal/task/process.go`
- Create: `internal/task/process_unix.go`
- Create: `internal/task/process_windows.go`
- Modify: `internal/task/process_test.go` (add `//go:build !windows` if it calls `syscall.Kill` directly)
- Modify: `internal/errorsx/errorsx.go`
- Modify: `internal/errorsx/errorsx_test.go`

**Interfaces:**
- Consumes: existing `task.ProcessSpec`, `task.RunProcess`.
- Produces:
  - `RunProcess(ctx context.Context, spec ProcessSpec, onLine func(stream, line string)) error` (unchanged signature on both Unix and Windows)
  - New error codes in `internal/errorsx`:
    - `CodeCUDAOrDriverError = "cuda_driver_error"`
    - `CodeDirectMLUnsupported = "directml_unsupported"`
    - `CodeDLLMissing = "dll_missing"`
  - `TranslateForOS(goos, raw string) AppError` (`Translate(raw)` delegates to `TranslateForOS(runtime.GOOS, raw)`)

- [ ] **Step 1: Write failing tests**
  In `internal/errorsx/errorsx_test.go`:
  - `TestTranslateForOSWindowsAllowsX86_64`: `TranslateForOS("windows", "detected x86_64")` does NOT return `CodeUnsupportedArch`, whereas `TranslateForOS("darwin", "detected x86_64 Intel Mac")` still returns `CodeUnsupportedArch`.
  - `TestTranslateForOSWindowsMessages`: verify Windows `CodeMissingLlamaCPP` mentions `llama.cpp` Windows / 设置指定目录 (not `brew install`), `CodePortInUse` matches `WSAEADDRINUSE` / `10048`, `CodeMetalOOM` matches `CUDA out of memory` / `torch.OutOfMemoryError` / `DirectML` allocation failure with VRAM advice, `CodeDLLMissing` matches `WinError 126` / `DLL load failed` / `c10.dll`, `CodeDirectMLUnsupported` matches `privateuseone` / `NotImplementedError` on DML / `HSA status error`, and `CodeCUDAOrDriverError` matches `CUDA driver version is insufficient` / `no kernel image`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/errorsx/... -v`
  Expected: FAIL (undefined `TranslateForOS` and new error codes).

- [ ] **Step 3: Split `process.go` into Unix & Windows implementations + update `errorsx.go`**
  - In `process.go`: keep `ProcessSpec`, `newCRLFSplitter`, stream scanning logic, and delegate process start/wait/terminate to `runOSProcess(ctx, cmd, onWait, closeReads)` implemented in `process_unix.go` (`Setpgid: true` + existing `SIGINT` → 2s → `SIGTERM` → 3s → `SIGKILL` negative PGID) and `process_windows.go` (`CREATE_NEW_PROCESS_GROUP` via `syscall.SysProcAttr{CreationFlags: 0x00000200, HideWindow: true}`, create a Windows Job Object via `kernel32.dll` `CreateJobObjectW` + `SetInformationJobObject` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `AssignProcessToJobObject`, and on `ctx` cancel call `TerminateJobObject` + fallback `exec.Command("taskkill", "/T", "/F", "/PID", pid)` and close handle). Ensure `HideWindow: true` so Python/uv/llama-server helpers don't flash black console windows on Windows!
  - Put `//go:build !windows` on `internal/task/process_test.go` only if it uses POSIX `syscall.Kill` / `/bin/sh`.
  - In `errorsx.go`: keep all existing macOS messages untouched when `goos == "darwin"`; add regexes and Windows-specific Chinese actionable guidance for `TranslateForOS("windows", raw)`.

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/task/... ./internal/errorsx/... -v && for pkg in ./internal/task ./internal/errorsx; do GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1; done`
  Expected: PASS and exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/task/ internal/errorsx/
  git commit -m "feat(task,errorsx): add Windows Job Object process cleanup and platform-aware errors"
  ```

---

### Task 3: Cross-Platform `sysmon` & GPU Detection / Capabilities Matrix (`internal/env/gpu.go`)

**Files:**
- Modify: `internal/sysmon/sysmon.go`
- Create: `internal/sysmon/sysmon_darwin.go`
- Create: `internal/sysmon/sysmon_windows.go`
- Create: `internal/sysmon/sysmon_other.go`
- Modify: `internal/sysmon/sysmon_test.go` (add `//go:build darwin` guard for `arm64` assertion)
- Create: `internal/env/gpu.go`
- Test: `internal/env/gpu_test.go`

**Interfaces:**
- Consumes: `config.Settings`.
- Produces:
  - `sysmon.Snapshot` keeps existing fields and adds `OSVersion string` (`json:"os_version"`).
  - `env.GPUInfo`:
    ```go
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
    ```
  - `env.BackendCapabilities`:
    ```go
    type BackendCapabilities struct {
        Backend             string   `json:"backend"`  // mlx | torch
        Provider            string   `json:"provider"` // mlx | cuda | xpu | rocm | directml | cpu
        SupportsLoRA        bool     `json:"supports_lora"`
        SupportsDoRA        bool     `json:"supports_dora"`
        SupportsQLoRA       bool     `json:"supports_qlora"`
        QLoRAExperimental   bool     `json:"qlora_experimental"`
        SupportsBF16        bool     `json:"supports_bf16"`
        SupportsFP16        bool     `json:"supports_fp16"`
        SupportsConvertMLX  bool     `json:"supports_convert_mlx"`
        SupportsNativeGGUF  bool     `json:"supports_native_gguf"`
        MaxRecommendedB     float64  `json:"max_recommended_params_b"`
        InstallSizeHintGB   string   `json:"install_size_hint_gb"`
        RequiredFreeDiskGB  float64  `json:"required_free_disk_gb"`
        Warnings            []string `json:"warnings"`
    }
    ```
  - `env.ParseNvidiaSMI(output string) []GPUInfo`
  - `env.ParseWin32VideoJSON(output string, osVersion string) []GPUInfo`
  - `env.MergeGPUCandidates(nvsmi, wmi []GPUInfo, osVersion string) []GPUInfo`
  - `env.IsOfficialWindowsROCmGPU(name, archTag, osVersion string) bool`
  - `env.SelectGPUAndProvider(gpus []GPUInfo, preferredProvider string, preferredIndex int) (selected *GPUInfo, provider string)`
  - `env.BuildCapabilities(goos, provider string, experimentalQLoRA bool, selected *GPUInfo) BackendCapabilities`
  - `env.IsWindows11OrNewer(osVersion string) bool` (Windows build >= 22000)

- [ ] **Step 1: Write failing tests in `internal/env/gpu_test.go`**
  - `TestParseNvidiaSMI`: parse CSV output with RTX 4060 Laptop (8188 MiB) + CUDA Version / driver version; assert `Vendor=="nvidia"`, `RecommendedProvider=="cuda"`, `VRAMBytes > 7*gib`.
  - `TestParseWin32VideoJSON_RX6750GRE_Win10` (Review Focus #1): simulate RX 6750 GRE 12GB (`VEN_1002&DEV_73DF`) with `AdapterRAM: 4293918720` (32-bit cap) AND a variant with `RegistryVRAMBytes: 12884901888`; assert:
    - When `RegistryVRAMBytes` is present → `VRAMGB ≈ 12.0`, `VRAMUncertain == false`.
    - When only ~4 GiB `AdapterRAM` is present → `VRAMUncertain == true`.
    - On `"Windows 10.0.19045"` → `RecommendedProvider == "directml"` and `ProviderNote` mentions DirectML / 0.5B–3B / Ubuntu ROCm.
  - `TestIsOfficialWindowsROCmGPU`: RX 7900 XTX on build `10.0.26100` (Win11) → `true`; RX 7900 XTX on build `10.0.19045` (Win10) → `false`; RX 6750 GRE (`gfx1031`) on Win11 → `false`; RX 9070 XT on Win11 → `true`; Ryzen AI Max+ 395 on Win11 → `true`; Radeon(TM) Graphics generic iGPU → `false`.
  - `TestSelectGPUAndProvider_HybridLaptop`: Intel UHD iGPU + RTX 4060 → selects RTX 4060 (`cuda`); AMD iGPU + Intel Arc A770 → selects Arc A770 (`xpu`); user `preferredIndex` overrides auto selection.
  - `TestBuildCapabilitiesMatrix`: verify exact capability flags for `mlx`, `cuda`, `xpu` (with/without `experimentalQLoRA`), `rocm` (with/without `experimentalQLoRA`), `directml` (`MaxRecommendedB == 3`, `SupportsQLoRA == false`, `SupportsBF16 == false`, `RequiredFreeDiskGB == 3`), `cpu` (`MaxRecommendedB == 1.5`, `RequiredFreeDiskGB == 2`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/env -run "Test(Parse|IsOfficial|SelectGPU|BuildCapabilities)" -v`
  Expected: FAIL (undefined symbols).

- [ ] **Step 3: Implement `sysmon` split and `internal/env/gpu.go`**
  - Split `sysmon.go` into `sysmon_darwin.go` (unchanged logic + `sw_vers -productVersion` best-effort `OSVersion`), `sysmon_windows.go` (`GlobalMemoryStatusEx` for total/used RAM, `GetDiskFreeSpaceExW` for disk free/total, `RtlGetVersion` or `kernel32.dll` / registry for `OSVersion` e.g. `10.0.19045`, CPU name from registry `HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString`), and `sysmon_other.go`. Guard `internal/sysmon/sysmon_test.go` with `//go:build darwin`.
  - Implement `internal/env/gpu.go` with conservative ROCm whitelist, `MergeGPUCandidates` (filling `nvidia-smi` accurate VRAM/driver/CUDA into WMI entry matched by normalized GPU name), `DetectWindowsGPUs(ctx)` (5s timeouts, PowerShell reading `Win32_VideoController` + registry `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\*\HardwareInformation.qwMemorySize` matched by driver desc; `nvidia-smi` probed from `PATH` + `%SystemRoot%\System32\nvidia-smi.exe` + `Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe`), and `BuildCapabilities`. Required free disk GB values: `cuda=6`, `xpu=5`, `rocm=8`, `directml=3`, `cpu=2`, `mlx=2`.

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/sysmon/... ./internal/env/... -v && for pkg in ./internal/sysmon ./internal/env; do GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1; done`
  Expected: PASS and exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/sysmon/ internal/env/gpu.go internal/env/gpu_test.go
  git commit -m "feat(sysmon,env): add Windows hardware monitor, GPU detection, and capability matrix"
  ```

---

### Task 4: Cross-Platform `env` Helpers, `FindLlamaCPP`, and Backwards-Compatible `Status`

**Files:**
- Create: `internal/env/platform_unix.go`
- Create: `internal/env/platform_windows.go`
- Modify: `internal/env/env.go`
- Modify: `internal/env/llamacpp.go`
- Modify: `internal/env/uv.go` (replace `isExecutableFile` & `bin/python` & `ResolveBundledUV` with platform helpers)
- Modify: `internal/env/diagnostics.go` (include GPU/provider info in diagnostics dump if helpful)
- Test: `internal/env/env_windows_test.go`

**Interfaces:**
- Consumes: Task 1 (`Paths.TorchVenvDir`, `Paths.GGUFToolsDir`, `Settings`), Task 3 (`GPUInfo`, `BackendCapabilities`, `DetectWindowsGPUs`, `SelectGPUAndProvider`, `BuildCapabilities`).
- Produces:
  - `VenvPythonPathForOS(goos, venvDir string) string` (Unix `bin/python`, Windows `Scripts\python.exe`)
  - `IsExecutableFileForOS(goos, path string) bool` (Windows checks regular file + ext ∈ `.exe`, `.cmd`, `.bat`, `.com` case-insensitively)
  - `ResolveBundledUVForOS(goos, exePath string) string` (Darwin `../Resources/bin/uv`, Windows `<exeDir>\resources\bin\uv.exe` or `<exeDir>\uv.exe`)
  - `FindLlamaCPPForOS(goos, customDir, ggufToolsDir, pathEnv string, extraPrefixes []string) LlamaCPPPaths` where `LlamaCPPPaths` has `QuantizePath`, `ServerPath`, `ConvertScriptPath string` (keep existing `FindLlamaCPP` wrapper signature for backward compatibility with existing tests/callers).
  - `Service.Backend() string` (`"mlx"` on darwin, `"torch"` on windows)
  - `Service.RuntimePythonPath() string` (`MLXPythonPath()` on darwin, `TorchPythonPath()` on windows)
  - `Service.TorchPythonPath() string`
  - `Service.HasGGUFDepsInTorchVenv(ctx context.Context) (bool, error)` (or reported via `runtime_probe.py` `gguf_version != ""` plus required packages probe)
  - `env.Status` extended (keeping all existing JSON fields intact):
    - `Platform string` (`json:"platform"`)
    - `Backend string` (`json:"backend"`)
    - `Provider string` (`json:"provider"`)
    - `InstalledProvider string` (`json:"installed_provider"`)
    - `ProviderMismatch bool` (`json:"provider_mismatch"`)
    - `OSVersion string` (`json:"os_version"`)
    - `GPUCandidates []GPUInfo` (`json:"gpu_candidates"`)
    - `SelectedGPU *GPUInfo` (`json:"selected_gpu,omitempty"`)
    - `VRAMGB float64` (`json:"vram_gb"`)
    - `RuntimeVenvReady bool` (`json:"runtime_venv_ready"`)
    - `TorchVersion string` (`json:"torch_version"`)
    - `LlamaServerPath string` (`json:"llama_server_path"`)
    - `Capabilities BackendCapabilities` (`json:"capabilities"`)
  - `provider_state.json` schema in `runtime/torch-venv/provider_state.json`: `{"provider":"directml","torch_version":"2.x.x","installed_at":...}`.

- [ ] **Step 1: Write failing tests in `internal/env/env_windows_test.go`**
  - `TestIsExecutableFileForOS`: `foo.exe` with mode `0644` returns `true` on `"windows"`, `false` on `"darwin"`; `script.py` returns `false` on `"windows"`.
  - `TestResolveBundledUVForOS`: Darwin resolves `App.app/Contents/Resources/bin/uv`; Windows resolves `<dir>\resources\bin\uv.exe` and `<dir>\uv.exe`.
  - `TestVenvPythonPathForOS`: Unix `bin/python`, Windows `Scripts\python.exe`.
  - `TestFindLlamaCPPForOSWindows`: finds `llama-quantize.exe`, `llama-server.exe`, and `convert_hf_to_gguf.py` prioritizing `customDir` → `ggufToolsDir` → `PATH` → Windows winget/Program Files/LocalAppData prefixes.
  - `TestDetectWindowsProviderMismatch` (Review Focus #5): write `provider_state.json` with `{"provider":"cpu"}`, inject `detectGPUsFn` returning RX 6750 GRE (`directml`), inject probe returning `torch_version != ""`, assert `Status.Provider == "directml"`, `Status.InstalledProvider == "cpu"`, `Status.ProviderMismatch == true`, `Status.RuntimeVenvReady == false`, `Status.ArchSupported == true`.
  - `TestDetectWindowsDirectMLReady`: matching `provider_state.json` (`"directml"`) + probe `dml_available: true` → `RuntimeVenvReady == true`, `ProviderMismatch == false`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/env -run "Test(IsExecutableFileForOS|ResolveBundledUVForOS|VenvPythonPathForOS|FindLlamaCPPForOSWindows|DetectWindows)" -v`
  Expected: FAIL.

- [ ] **Step 3: Implement helpers, `FindLlamaCPPForOS`, and `Detect` branching**
  - Add `detectGPUsFn func(ctx context.Context) []GPUInfo` and `goos string` (default `runtime.GOOS`) injection fields on `env.Service` for clean macOS unit testing.
  - Update `existingAncestor` to return `filepath.VolumeName(cur) + string(filepath.Separator)` on Windows instead of `"/"`.
  - In `env.Detect`: on `"darwin"`, keep existing MLX detection and mirror `Platform="darwin"`, `Backend="mlx"`, `Provider="mlx"`, `RuntimeVenvReady=status.MLXVenvReady`, `Capabilities=BuildCapabilities("darwin","mlx",false,nil)`; on `"windows"`, set `ArchSupported = snap.Arch == "amd64"`, call `detectGPUsFn`, pick `SelectedGPU` + `Provider`, read `provider_state.json` from `TorchVenvDir`, probe `torch-venv`, compute `ProviderMismatch`, check `GGUFVenvReady` via `gguf` deps inside `torch-venv` (reused on Windows!). Also probe `llama-server` / `llama-server.exe` via `FindLlamaCPPForOS`.

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/env/... -v && GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null ./internal/env`
  Expected: PASS (all existing macOS tests + new Windows tests green).

- [ ] **Step 5: Commit**
  ```bash
  git add internal/env/
  git commit -m "feat(env): add cross-platform helpers, llama-server detection, and torch-venv status"
  ```

---

### Task 5: Two-Step `torch-venv` Provisioning & Windows Pinned `convert_hf_to_gguf.py` Downloader

**Files:**
- Create: `internal/env/torch_install.go`
- Modify: `internal/env/uv.go`
- Test: `internal/env/torch_install_test.go`

**Interfaces:**
- Consumes: Task 1 (`Settings.PyTorchIndexURL`, `Paths.TorchVenvDir`, `Paths.GGUFToolsDir`), Task 3 (`BackendCapabilities.RequiredFreeDiskGB`), Task 4 (`Service.TorchPythonPath`, `VenvPythonPathForOS`, `upsertEnv`).
- Produces:
  - Constants (single source of truth):
    - `TorchIndexCUDA124 = "https://download.pytorch.org/whl/cu124"`
    - `TorchIndexCUDA126 = "https://download.pytorch.org/whl/cu126"`
    - `TorchIndexCUDA128 = "https://download.pytorch.org/whl/cu128"`
    - `TorchIndexXPU = "https://download.pytorch.org/whl/xpu"`
    - `TorchIndexROCmWinDefault = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"` (overridable via `Settings.PyTorchIndexURL`)
    - `TorchIndexCPU = "https://download.pytorch.org/whl/cpu"`
    - `PinnedLlamaCPPCommit = "<pinned commit SHA>"` (pick a real stable release tag/commit verified or clearly documented constant) and `PinnedGGUFVersion` matching it.
  - `ResolveTorchIndexURL(provider, cudaVersion, overrideURL string) string`
  - `BuildTorchVenvCmds(uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL string, baseEnv []string) ([]task.ProcessSpec, error)`
  - `BuildTorchGGUFDepsCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec` (installs `gguf==<PinnedGGUFVersion>`, `sentencepiece`, `protobuf`, `numpy` into `torch-venv` with torch constraint!)
  - `WriteTorchConstraintsFile(constraintsPath, torchVersion string) error`
  - `(s *Service) EnsureRuntimeVenv(ctx context.Context, pypiMirror string, upgrade bool, onLog func(string)) error` (routes to `EnsureMLXVenv` on darwin, `EnsureTorchVenv` on windows)
  - `(s *Service) EnsureTorchVenv(ctx context.Context, provider, pypiMirror string, upgrade bool, onLog func(string)) error` (includes disk preflight check, clears/recreates venv when switching incompatible provider, writes `provider_state.json` after reading installed `torch` version, writes `torch_constraints.txt` so step 2 never overwrites GPU `torch`!)
  - `(s *Service) DownloadConvertHFToGGUF(ctx context.Context, onLog func(string)) (string, error)` (downloads `convert_hf_to_gguf.py` to `paths.GGUFToolsDir` with atomic write, checks if script requires `gguf-py` or only PyPI `gguf`).

- [ ] **Step 1: Write failing tests in `internal/env/torch_install_test.go`**
  - `TestResolveTorchIndexURL`: CUDA 12.8 → `cu128`, CUDA 12.6 → `cu126`, CUDA 12.4 → `cu124`, XPU → `xpu`, ROCm → default Radeon URL, override URL wins for any provider.
  - `TestBuildTorchVenvCmds_TwoStepMirrorSafety` (Review Focus #3): for `cuda`, `xpu`, `rocm`, `directml`, `cpu` with `pypiMirror="tsinghua"`:
    - Assert step installing `torch` / `torch-directml` does NOT pass `TsinghuaPyPIIndexURL`.
    - Assert the HF ecosystem install step passes `-c <constraintsFile>` (protecting installed `torch` version) and respects `TsinghuaPyPIIndexURL`.
  - `TestEnsureTorchVenv_DiskPreflightBlocksInsufficientSpace`: mock `readSysmonFn` returning `1.5 GiB` free for `cuda` (requires `6 GB`) and verify error returned before `runProcessFn` is called.
  - `TestEnsureTorchVenv_WritesProviderState`: mock `runProcessFn` success + probe returning `torch_version`, assert `provider_state.json` contains expected `provider` and `torch_version`.
  - `TestEnsureTorchVenv_RebuildsOnProviderSwitch`: existing `provider_state.json` says `cpu`, requested `directml` → venv creation command runs (clean rebuild).
  - `TestDownloadConvertHFToGGUF`: serve fake script via `httptest.NewServer`, verify atomic write to `paths.GGUFToolsDir/convert_hf_to_gguf.py` and SHA/non-empty validation; HTTP 500 leaves no partial file.

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/env -run "Test(ResolveTorchIndexURL|BuildTorchVenvCmds|EnsureTorchVenv|DownloadConvertHFToGGUF)" -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `internal/env/torch_install.go` and hook `EnsureRuntimeVenv` / `EnsureGGUFVenv` in `uv.go`**
  - On Windows inside `EnsureTorchVenv`, after step 1 installs `torch` (or `torch-directml`), run a tiny `python -c "import torch; print(torch.__version__)"` via `runProcessFn`/exec to capture the exact installed version (including `+cu124`/`+xpu` local tag), write `torch_constraints.txt` containing `torch==<exact>`, and pass `-c <constraintsFile>` to the HF package install command (plus `BuildTorchGGUFDepsCmds` later reuses the exact same `torch_constraints.txt`!).
  - When `s.goos == "windows"`, `EnsureGGUFVenv` routes to installing GGUF Python deps into `torch-venv` (reusing `torch`) and calling `DownloadConvertHFToGGUF`.

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/env/... -v && GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null ./internal/env`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/env/
  git commit -m "feat(env): add two-step torch-venv installer, constraints guard, and GGUF script downloader"
  ```

---

### Task 6: Python `torch` Backend Scripts & Unit Tests

**Files:**
- Modify: `python/runtime_probe.py`
- Create: `python/torch_train_helper.py`
- Create: `python/torch_fuse_helper.py`
- Create: `python/torch_server_helper.py`
- Modify: `python/compare_helper.py` (add `--backend=mlx|torch` dispatch)
- Modify: `python/embed_test.go`
- Create: `python/test_torch_helpers.py` (stdlib `unittest`, runs with zero GPU/torch required using mock/pure helper tests)

**Interfaces:**
- Consumes: `python/embed.go` (`//go:embed *.py` auto-embeds all new `.py` files).
- Produces:
  - `runtime_probe.py` stdout JSON adds: `torch_version`, `cuda_available`, `xpu_available`, `dml_available`, `rocm_version`, `bitsandbytes_version`, `peft_version`, `trl_version`, `gguf_version`, `device_name`, `backend_error` (all `""`/`false` when absent; macOS fast-path skips importing `torch` if package metadata not installed!).
  - `torch_train_helper.py --config <json_path>`:
    - Config JSON fields: `model_path`, `data_dir` (`train.jsonl`/`valid.jsonl`), `adapter_dir`, `provider` (`cuda|xpu|rocm|directml|cpu`), `gpu_index`, `mode` (`lora|dora|qlora`), `dtype` (`auto|fp32|fp16|bf16`), `iters`, `batch_size`, `learning_rate`, `max_seq_length`, `num_layers`, `lora_rank`, `lora_scale`, `lora_dropout`, `grad_checkpoint`, `mask_prompt`, `steps_per_report`, `steps_per_eval`, `save_every`, `val_batches`, `seed`, `resume_from_checkpoint`.
    - Checkpoints saved to `<adapter_dir>/checkpoints/step-<N>/` (`adapter_config.json` + `adapter_model.safetensors`), final/latest copied to `<adapter_dir>/` root.
    - Structured stdout JSON events (1 object per line, flushed immediately):
      - `{"event":"init","provider":...,"device":...,"dtype":...,"trainable_params":...}`
      - `{"event":"metric","split":"train"|"val","step":N,"loss":F,"lr":F,"it_per_sec":F,"tok_per_sec":F,"peak_mem_gb":F}`
      - `{"event":"saved","step":N,"path":"..."}`
      - `{"event":"done","final_step":N,"best_val_loss":F}`
      - `{"event":"error","code":"...","message":"..."}`
  - `torch_fuse_helper.py --model <dir> --save-path <dir> [--adapter-path <dir>] [--dtype fp16|bf16|fp32]` (merges PEFT adapter if given, copies tokenizer files, emits progress JSON lines).
  - `compare_helper.py`: supports optional `--backend=mlx|torch` (default `mlx` so existing callers unchanged) and `--provider=...` / `--gpu-index=...`.
  - `torch_server_helper.py --model <dir> [--adapter-path <dir>] --host 127.0.0.1 --port <N> --provider <p> [--gpu-index <idx>]`: stdlib `ThreadingHTTPServer` implementing `GET /v1/models` and `POST /v1/chat/completions` (both `stream: true` SSE and non-streaming JSON).

- [ ] **Step 1: Write failing tests in `python/test_torch_helpers.py` and update `python/embed_test.go`**
  - In `python/embed_test.go`: assert `torch_train_helper.py`, `torch_fuse_helper.py`, `torch_server_helper.py` are embedded; assert `runtime_probe.py` outputs all new keys cleanly.
  - In `python/test_torch_helpers.py`:
    - Test `torch_train_helper.resolve_dtype(provider, requested)` (`directml` rejects `bf16` → `fp16`/`fp32`; `cpu` → `fp32`; `cuda`/`xpu`/`rocm` respect preference).
    - Test `torch_train_helper.resolve_lora_target_modules(num_layers)` and `format_sample_for_sft(obj, tokenizer)` (`messages`, `text`, `prompt_completion`, UTF-8-SIG BOM tolerance, `mask_prompt`).
    - Test `torch_train_helper.emit_event(...)` produces single-line valid JSON matching Go schema (`event`, `split`, `step`, `loss`, `lr`, `it_per_sec`, `tok_per_sec`, `peak_mem_gb`).
    - Test `torch_train_helper.validate_provider_options(cfg)` rejects `qlora`/`dora` on `directml` and `cpu` with clear Chinese error message.
    - Test `torch_server_helper.build_chat_prompt` / SSE chunk formatting (`data: {...}\n\n` + `data: [DONE]\n\n`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `python3 -m unittest python/test_torch_helpers.py -v && go test ./python/... -v`
  Expected: FAIL (missing scripts/functions).

- [ ] **Step 3: Implement Python helper scripts**
  - `runtime_probe.py`: check `importlib.metadata` first; only `import torch` when `torch` is installed! Guard `import torch_directml` in `try/except`.
  - `torch_train_helper.py`: use a clean, explicit PyTorch training loop (not opaque `Trainer` defaults that break on DirectML `pin_memory` / fused AdamW / AMP GradScaler). Support `cuda` (`BitsAndBytesConfig` 4-bit NF4 for `qlora`, `use_dora=True` for `dora`), `xpu`, `rocm`, `directml` (`torch_directml.device(idx)`, `use_cache=False`, forced `gradient_checkpointing`, standard `torch.optim.AdamW`, automatic `fp16` → `fp32` retry on unsupported DML dtype op with warning event), and `cpu`. Ensure `save_pretrained` writes `adapter_config.json` + `adapter_model.safetensors` under `checkpoints/step-<N>/` and syncs final output to `adapter_dir/`.
  - `torch_fuse_helper.py`: load on CPU in requested dtype (`fp16`/`bf16`/`fp32`) to avoid blowing VRAM during merge, optionally apply `PeftModel.from_pretrained`, `merge_and_unload()`, save weights and tokenizer cleanly.
  - `compare_helper.py`: add `--backend=torch` branch using `transformers`/`peft` (preserving exact existing JSON stdout format and `--backend=mlx` default).
  - `torch_server_helper.py`: stdlib HTTP server with `TextIteratorStreamer` running generation in background thread so SSE streams token-by-token cleanly, plus `GET /v1/models` returning `{"object":"list","data":[...]}`.

- [ ] **Step 4: Run syntax check + Python & Go embed tests**
  Run: `python3 -m py_compile python/*.py && python3 -m unittest python/test_torch_helpers.py -v && go test -race ./python/... -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add python/
  git commit -m "feat(python): add torch train/fuse/server/compare helpers and extend runtime_probe"
  ```

---

### Task 7: `internal/model` (`Format`, HF Presets) & `internal/train` (Dual Backend, JSON Events, VRAM Estimate)

**Files:**
- Modify: `internal/model/scanner.go`
- Modify: `internal/model/catalog.go`
- Modify: `internal/model/service.go`
- Modify: `internal/train/config.go`
- Modify: `internal/train/parser.go`
- Modify: `internal/train/service.go`
- Test: `internal/model/catalog_test.go`, `internal/train/torch_backend_test.go`

**Interfaces:**
- Consumes: Task 4 (`env.Service.Backend()`, `RuntimePythonPath()`, `Status.Provider`, `Status.VRAMGB`, `Status.Capabilities`), Task 6 (`torch_train_helper.py` config & JSON events).
- Produces:
  - `model.FormatMLX = "mlx"`, `model.FormatHF = "hf"`
  - `ModelRecord.Format string` (`json:"format"`) — detected dynamically from `config.json` (`quantization.bits` / `mlx` markers or repo prefix `mlx-community/` → `"mlx"`, otherwise `"hf"`).
  - `model.PresetsForBackend(backend string) []PresetModel` (`"mlx"` returns existing `defaultPresets`, `"torch"` returns `hfDefaultPresets` with `Qwen/Qwen2.5-0.5B-Instruct`, `1.5B`, `3B`, `7B`, `meta-llama/Llama-3.2-1B-Instruct`, `3B`, etc.).
  - `train.RunConfig` adds optional `Provider string` (`json:"provider"`), `DType string` (`json:"dtype"`).
  - `train.ParseJSONEventLine(line string) (ev TrainEvent, ok bool)` (handles `init`, `metric`, `saved`, `done`, `error`; non-JSON or noisy lines return `ok=false` cleanly).
  - `train.BuildTorchConfigJSON(cfg RunConfig, modelPath, dataDir, adapterDir, resumeDir, provider string, gpuIndex int) ([]byte, error)`
  - `train.EstimateMemoryForBackend(cfg RunConfig, modelSizeBytes int64, backend, provider string, budgetGB float64) MemoryEstimate` (Windows uses GPU VRAM budget and higher FP32/DirectML factors; macOS calls existing formula untouched).

- [ ] **Step 1: Write failing tests**
  - `internal/model/catalog_test.go`:
    - `PresetsForBackend("mlx")` returns `mlx-community/*-4bit` unchanged.
    - `PresetsForBackend("torch")` returns only standard HF repos (no `mlx-community/`), includes `Qwen/Qwen2.5-0.5B-Instruct` & `1.5B`.
    - `DetectModelFormat` classifies `mlx-community` quantization JSON as `"mlx"` and standard `config.json` (`torch_dtype: "bfloat16"`) as `"hf"`.
    - `StartConvert` on `backend == "torch"` returns friendly error indicating HF转MLX is macOS-only.
  - `internal/train/torch_backend_test.go`:
    - `TestParseJSONEventLine_MixedNoise` (Review Focus #4): pass progress bar noise, Python UserWarning, truncated JSON, valid `metric` (`train` and `val`), `saved`, `done`, `error` lines; verify noise returns `ok=false` without error and valid `metric` maps directly into `MetricPoint`.
    - `TestStartTorchBackend_RejectsMLXModel`: attempting to train a `format=="mlx"` model on `torch` backend fails early with clear Chinese message.
    - `TestStartTorchBackend_RejectsUnsupportedMode`: attempting `qlora` or `dora` when `directml` capabilities disallow it fails early before spawning process.
    - `TestStartTorchBackend_SpawnsHelperAndForksPEFTCheckpoint`: mock `runProcessFn`, verify `torch_train_helper.py --config <path>` command, `config.json` content, `train:metric` callbacks firing from JSON events, and fork-resume using `checkpoints/step-<N>/` into a brand-new `adapter_dir`.
    - `TestEstimateMemoryForBackend_DirectMLUsesVRAM`: verify denominator is VRAM (`12 GB`) and DirectML/FP32 estimate is higher than CUDA QLoRA.

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/model/... ./internal/train/... -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `internal/model` and `internal/train` updates**
  - Note: Do NOT add a breaking DB migration for `ModelRecord.Format`; compute `Format` from `config.json` / `repo_id` via `DetectModelFormat(localPath, repoID)` when loading/scanning!
  - In `internal/train/service.go`: route `Start` by `s.envSvc.Backend()`. For `"torch"`, save config JSON as `train_config.json` inside `adapter_dir` (and persist it into `training_runs.config_yaml` column so existing schema works unchanged), parse stdout via `ParseJSONEventLine`, emit metrics and log `init`/`saved`/`error` messages cleanly. Keep `resolveCheckpointPath` matching both `^(\d+)_adapters\.safetensors$` (MLX) and `checkpoints/step-<N>` (PEFT).

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/model/... ./internal/train/... -v && for pkg in ./internal/model ./internal/train; do GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1; done`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/model/ internal/train/
  git commit -m "feat(model,train): add HF presets, format detection, torch backend routing, and JSON metrics"
  ```

---

### Task 8: `internal/adapter` (PEFT Checkpoints & Fuse) & `internal/export` (Windows Unified `llama.cpp`)

**Files:**
- Modify: `internal/adapter/service.go`
- Modify: `internal/export/planner.go`
- Modify: `internal/export/service.go`
- Test: `internal/adapter/torch_adapter_test.go`, `internal/export/windows_export_test.go`

**Interfaces:**
- Consumes: Task 4 (`env.Status.Backend`, `RuntimePythonPath`, `LlamaQuantizePath`, `ConvertScriptPath`), Task 6 (`torch_fuse_helper.py`, `compare_helper.py --backend=torch`).
- Produces:
  - `adapter` checkpoint scanner discovers both MLX (`adapters.safetensors` / `<N>_adapters.safetensors`) and PEFT (`adapter_model.safetensors` / `checkpoints/step-<N>/`) layouts; `AdapterRecord.Format string` (`"mlx"` | `"peft"`).
  - `adapter.StartFuse` on `"torch"` routes to `torch_fuse_helper.py`, stores `export_jobs.target_format = "hf"`, registers fused model with `source = "fused"`.
  - `adapter.StartCompare` routes `--backend=torch` (and `--provider`, `--gpu-index`) when `backend == "torch"`.
  - `export.BuildPlanForBackend(backend, modelType string, quantBits int, modelSizeBytes int64, target TargetFormat, llamaReady, ggufVenvReady bool) Plan` (keeps existing `BuildPlan` delegating with `"mlx"`).
  - On `"torch"`, `RouteNativeF16` is never chosen; `needsGGUFVenv` checks `torch-venv` GGUF deps; `export.Service` calls `torch_fuse_helper.py` when `hasAdapter` is true, or skips fuse directly into `convert_hf_to_gguf.py` for unquantized HF base model with no adapter, then runs `llama-quantize.exe` for quantized targets.

- [ ] **Step 1: Write failing tests**
  - `internal/adapter/torch_adapter_test.go`:
    - Scan PEFT adapter dir with `adapter_model.safetensors` + `checkpoints/step-50/` + `checkpoints/step-100/` → returns 3 checkpoints sorted with `IsFinal` on root and `Step` 50/100.
    - `StartFuse` on `torch` backend invokes `torch_fuse_helper.py --model ... --adapter-path ... --save-path ...` and records `target_format="hf"`.
    - `StartCompare` on `torch` backend passes `--backend=torch` in two sequential process invocations.
  - `internal/export/windows_export_test.go`:
    - `BuildPlanForBackend("torch", "llama", 0, 1*gib, TargetF16, true, true)` selects `RouteLlamaCPP` (never `RouteNativeF16`).
    - Export on `torch` backend with no adapter + `quantBits==0` skips fuse and runs `torchPython convert_hf_to_gguf.py ...` + `llama-quantize.exe`.
    - Export on `torch` backend with adapter runs `torch_fuse_helper.py` → `convert_hf_to_gguf.py` → `llama-quantize.exe`.
    - Export missing `convert_hf_to_gguf.py` returns Windows guidance message (click 补齐 GGUF 依赖, no `brew install`).

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/adapter/... ./internal/export/... -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `internal/adapter` and `internal/export` updates**
  - Keep existing MLX paths and test expectations untouched.
  - Handle staging for PEFT checkpoints (copy directory `adapter_config.json` + `adapter_model.safetensors` into staged dir) cleanly on Windows without POSIX symlink issues.

- [ ] **Step 4: Run tests and cross-compile check**
  Run: `go test -race ./internal/adapter/... ./internal/export/... -v && for pkg in ./internal/adapter ./internal/export; do GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1; done`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/adapter/ internal/export/
  git commit -m "feat(adapter,export): support PEFT checkpoints, torch fuse, and Windows GGUF export"
  ```

---

### Task 9: `internal/server` (`GGUFPath`, `llama-server.exe`, `torch_server_helper.py`) & `app.go` Bindings

**Files:**
- Modify: `internal/server/service.go`
- Modify: `app.go`
- Test: `internal/server/windows_server_test.go`

**Interfaces:**
- Consumes: Task 4 (`env.Status.LlamaServerPath`, `Backend`, `Provider`, `SelectedGPU`), Task 5 (`EnsureRuntimeVenv`, `DownloadConvertHFToGGUF`), Task 6 (`torch_server_helper.py`).
- Produces:
  - `server.ServerConfig` adds `GGUFPath string` (`json:"gguf_path"`), `GPULayers int` (`json:"gpu_layers"`, optional default `-1` meaning auto/all when using `llama-server`).
  - Routing rules (Decision 1.A):
    - If `GGUFPath != ""` AND `AdapterID != ""`: return error `"GGUF 格式暂不支持直接挂载 PEFT LoRA，请先融合后再导出 GGUF"`.
    - If `GGUFPath != ""` AND `LlamaServerPath == ""`: return error guiding user to install/configure `llama.cpp` (`llama-server.exe`) — do NOT fall back to `torch_server_helper.py`.
    - If `GGUFPath != ""` AND `LlamaServerPath != ""`: spawn `llama-server` with `--host 127.0.0.1 --port <free> -m <GGUFPath> -ngl <layers>`.
    - If `ModelID != ""` and `backend == "torch"`: spawn `torch_server_helper.py --model <dir> [--adapter-path <staged>] --host 127.0.0.1 --port <free> --provider <p> [--gpu-index <idx>]`.
    - If `ModelID != ""` and `backend == "mlx"`: existing `python -m mlx_lm.server` untouched.
  - New `app.go` Wails bindings:
    - `EnvInstallRuntime(pypiMirror string, upgrade bool) error` (aliases to `EnsureRuntimeVenv`; keep `EnvInstallMLX` working as alias for compatibility)
    - `EnvDownloadGGUFScript() (string, error)`
    - `DialogPickGGUFFile() (string, error)` (opens native file picker filtered to `*.gguf`)
    - Update `ModelPresets()` to call `model.PresetsForBackend(a.envSvc.Backend())`.

- [ ] **Step 1: Write failing tests in `internal/server/windows_server_test.go`**
  - `TestServerStart_GGUFWithAdapterRejected`: non-empty `GGUFPath` + `AdapterID` fails with clear Chinese error.
  - `TestServerStart_GGUFMissingLlamaServerErrorsWithoutFallback`: `GGUFPath` set while `LlamaServerPath == ""` returns error mentioning `llama-server` (never launches Python).
  - `TestServerStart_GGUFLaunchesLlamaServerArgs`: verifies `llama-server --host 127.0.0.1 --port <N> -m <gguf> -ngl ...`.
  - `TestServerStart_TorchModelLaunchesTorchServerHelper`: verifies `torch_server_helper.py` invoked with `--model`, optional `--adapter-path`, `--provider`, `--gpu-index`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `go test ./internal/server/... -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `internal/server/service.go` routing and `app.go` bindings**
  - Reuse existing reverse proxy, API key auth, `/v1/models` readiness poll, `<think>` parser, and KB RAG injection completely untouched.
  - Note: in `app.go`, ensure `EnvInstallMLX` delegates to `EnsureRuntimeVenv` or keep `EnvInstallRuntime` alongside it so no existing call breaks.

- [ ] **Step 4: Run tests and regenerate Wails bindings + cross-compile check**
  Run: `go test -race ./internal/server/... . -v && for pkg in ./internal/server .; do GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1; done`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```bash
  git add internal/server/ app.go
  git commit -m "feat(server,app): add llama-server GGUF routing, torch_server fallback, and Wails bindings"
  ```

---

### Task 10: Capability-Driven Frontend UI Updates

**Files:**
- Modify: `frontend/src/lib/wails.ts`
- Modify: `frontend/src/stores/env.ts`
- Modify: `frontend/src/App.vue`
- Modify: `frontend/src/components/OnboardingWizard.vue`
- Modify: `frontend/src/components/MemoryMeter.vue`
- Modify: `frontend/src/views/SettingsView.vue`
- Modify: `frontend/src/views/ModelsView.vue`
- Modify: `frontend/src/views/TrainView.vue`
- Modify: `frontend/src/views/AdaptersView.vue`
- Modify: `frontend/src/views/ExportView.vue`
- Modify: `frontend/src/views/ApiChatView.vue`
- (Regenerated) `frontend/wailsjs/go/main/App.d.ts`, `App.js`, `models.ts`

**Interfaces:**
- Consumes: Task 4 (`env.Status` extended fields), Task 7 (`ModelRecord.Format`, `PresetsForBackend`), Task 9 (`ServerConfig.GGUFPath`, `EnvInstallRuntime`, `EnvDownloadGGUFScript`, `DialogPickGGUFFile`).
- Produces: complete frontend handling of both `backend === "mlx"` (identical to existing macOS UX) and `backend === "torch"` (Windows N/I/A/DirectML/CPU UX).

- [ ] **Step 1: Regenerate Wails bindings**
  Run: `wails generate module`
  Expected: `frontend/wailsjs/` reflects all new Go struct fields and RPC bindings with exit 0.

- [ ] **Step 2: Update `wails.ts` and `stores/env.ts`**
  - Expose computed helpers on `envStore`: `backend` (`'mlx' | 'torch'`), `isTorch`, `runtimeReady` (checks `runtime_venv_ready`, falling back to `mlx_venv_ready`), `provider`, `providerMismatch`, `capabilities`, `vramGB`, `gpuCandidates`, `llamaServerPath`.
  - Wrap new calls: `env.installRuntime`, `env.downloadGGUFScript`, `dialog.pickGGUFFile`.

- [ ] **Step 3: Update views & components minimally for dual backend**
  - `App.vue`: check `envStore.runtimeReady` instead of `mlxReady`; switch header subtitle dynamically when `isTorch`.
  - `OnboardingWizard.vue` & `SettingsView.vue`: switch `mlx-venv` vs `torch-venv` labels; add GPU device & Provider selector (`preferred_provider`, `preferred_gpu_index`), `experimental_qlora` toggle (shown for `xpu`/`rocm`), optional `pytorch_index_url` override field, `provider_mismatch` banner prompting reinstall/rebuild, DirectML 0.5B–3B risk warning, `llama-server` status, and Windows GGUF script download button.
  - `MemoryMeter.vue`: accept label/unit prop so Windows shows `显存（VRAM）` rather than `统一内存`.
  - `ModelsView.vue`: hide「HF 转 MLX」Tab when `isTorch`; adjust search placeholder to HF repos (`Qwen/Qwen2.5-0.5B-Instruct`); tag any imported MLX model as `仅 macOS MLX 可训练`.
  - `TrainView.vue`: disable/grey out `dora`, `qlora`, `bf16` when disallowed by `capabilities` with tooltip reason; show DirectML warning banner (`建议 0.5B–3B 小模型 LoRA，速度较慢`) when `provider === 'directml'`; block starting training on `format === 'mlx'` models when `isTorch`.
  - `AdaptersView.vue` & `ExportView.vue`: dynamic labels (`融合为独立 HF 模型`, `复用 torch-venv 并自动下载 convert_hf_to_gguf.py`); hide native F16 MLX hint on `isTorch`.
  - `ApiChatView.vue` (Decision 1.A): add radio/tab toggle `目录模型 / GGUF 文件` (listing completed `.gguf` export jobs + native file picker via `DialogPickGGUFFile`); when `GGUF 文件` mode is selected, clear and hide the LoRA Adapter dropdown and display `"GGUF 模型需先融合再导出，不支持动态挂载 PEFT LoRA"`.

- [ ] **Step 4: Type-check and production build**
  Run: `pnpm --dir frontend exec vue-tsc --noEmit && pnpm --dir frontend build`
  Expected: PASS with zero TypeScript errors and clean Vite output.

- [ ] **Step 5: Commit**
  ```bash
  git add frontend/
  git commit -m "feat(ui): adapt frontend views for Windows torch backend, GPU tiers, and GGUF chat"
  ```

---

### Task 11: Windows NSIS Packaging, Docs & Full Cross-Platform Verification

**Files:**
- Create: `scripts/package-windows.sh`
- Create/Modify: `build/windows/installer/project.nsi` (generate via `wails build` first if absent, then customize to bundle `uv.exe`, `THIRD_PARTY_NOTICES.md`, and `README.md` into `$INSTDIR\resources\bin\uv.exe` and `$INSTDIR\`)
- Modify: `README.md` (add Windows build/packaging & Win10 RX 6750 GRE notes, noting `-webview2 download` requires internet on first install if WebView2 is absent)
- Modify: `THIRD_PARTY_NOTICES.md` (add PyTorch, `transformers`, `peft`, `trl`, `bitsandbytes`, `torch-directml`, `llama.cpp` Windows notes)

**Interfaces:**
- Consumes: Tasks 1–10 complete.
- Produces: reproducible `scripts/package-windows.sh` and verified cross-compiled `build/bin/mlx-workbench.exe` (and NSIS installer when `uv.exe` is provided).

- [ ] **Step 1: Generate default Windows Wails scaffold and write `scripts/package-windows.sh`**
  - Run `CGO_ENABLED=0 wails build -platform windows/amd64` once to verify compilation and materialize `build/windows/` if absent.
  - Customize `build/windows/installer/project.nsi` to bundle `resources\bin\uv.exe`, `THIRD_PARTY_NOTICES.md`, and `README.md` from `packaging-bin/windows/`.
  - Write `scripts/package-windows.sh`: checks `packaging-bin/windows/uv.exe` (or `UV_WIN_BIN`), copies into staging dir consumed by NSIS, runs `CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean`, verifies installer artifact exists under `build/bin/`.

- [ ] **Step 2: Update `README.md` and `THIRD_PARTY_NOTICES.md`**
  - Document Windows runtime requirements (no system Python/CUDA Toolkit needed; drivers only; Win10 WebView2 online bootstrapper), N/I/A/DirectML capability matrix & Win10 RX 6750 GRE expectations, `uv.exe` download URL (`uv-x86_64-pc-windows-msvc.zip`), and `llama-server.exe` Vulkan recommendation.

- [ ] **Step 3: Run full verification suite on macOS**
  Run:
  ```bash
  go vet ./...
  go test -race ./...
  GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go vet ./...
  for pkg in $(go list ./internal/... ./python .); do
    GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c -o /dev/null "$pkg" || exit 1
  done
  python3 -m py_compile python/*.py
  python3 -m unittest python/test_torch_helpers.py -v
  pnpm --dir frontend exec vue-tsc --noEmit
  pnpm --dir frontend build
  CGO_ENABLED=0 wails build -platform windows/amd64
  bash -n scripts/package-windows.sh
  ```
  Expected: every command exits 0. (If `uv.exe` is not yet downloaded locally, explicitly report that full `-nsis` installer execution requires placing `uv.exe` in `packaging-bin/windows/uv.exe` — never fabricate a fake `uv.exe`.)

- [ ] **Step 4: Commit**
  ```bash
  git add scripts/package-windows.sh build/windows/ README.md THIRD_PARTY_NOTICES.md docs/superpowers/
  git commit -m "build(windows): add NSIS packaging script, docs, and complete Windows compat"
  ```

---

## Self-Review Notes

- **Spec coverage**: Checked every section of `2026-12-25-windows-compat-design.md` — OS split (`config`, `task`, `sysmon`, `env`, `errorsx`), GPU detection + conservative ROCm whitelist + capability matrix, two-step `torch-venv` + constraints guard + `provider_state.json`, GGUF reuse + pinned `convert_hf_to_gguf.py` downloader, all 5 Python helpers, `model`/`train`/`adapter`/`export`/`server` routing, Decision 1.A (`GGUFPath` + hide Adapter dropdown), Decision 2.A (auto-download pinned `convert_hf_to_gguf.py`), Decision 3.A (`-webview2 download`), direct Job Object stop, `frontend/` views, NSIS packaging, and Win10 RX 6750 GRE verification notes are all mapped to tasks.
- **Type consistency**: `Paths.TorchVenvDir` / `GGUFToolsDir`, `env.GPUInfo`, `env.BackendCapabilities`, `env.Status` extensions, `model.FormatMLX` / `FormatHF`, `train.ParseJSONEventLine`, `server.ServerConfig.GGUFPath`, `EnvInstallRuntime`, `EnvDownloadGGUFScript`, `DialogPickGGUFFile` match consistently across tasks.
- **Review Focus tests**: #1 (`AdapterRAM` 32-bit cap) → Task 3; #2 (case-insensitive Windows `IsProtectedPath`) → Task 1; #3 (`torch` constraints guard in step 2) → Task 5; #4 (mixed stdout noise with JSON events) → Task 7; #5 (`provider_state.json` mismatch detection) → Task 4.
