# MLX 工作台 · Windows 跨平台兼容设计文档（方案 A）

- **日期**：2026-12-25
- **状态**：已确认（准备制定实施计划）
- **范围**：保留 macOS（Apple Silicon `mlx-lm`）现有体验不变，新增 `windows/amd64` 兼容支持，主力支持 **N 卡（CUDA）**，兼顾 **I 卡（XPU）** 与 **A 卡（官方 Windows ROCm + `torch-directml` 兜底）**，并打通 NSIS 安装包构建。

---

## 1. 背景与意图

当前项目基于 **Wails v2 + Go（纯 Go `modernc.org/sqlite`，无 CGO）+ Vue 3 + `uv` 隔离环境**构建，壳层天然跨平台，但核心业务（路径、进程清理、凭证、硬件监控、错误规则、推荐模型与训练/融合/推理/导出子进程）深度绑定了 macOS Apple Silicon 与 `mlx-lm`。

开发者本机开发与打包环境为 **macOS（`go 1.27.4`、`wails v2.17.1`、`makensis v3.13`、`uv` 均已就绪）**，可用于真机验证的 Windows 设备为 **Windows 10 + AMD Radeon RX 6750 GRE 12GB（RDNA2 / `gfx1031`）**。因此本设计既要保证 N 卡与 I 卡架构完整、可即用，也要诚实、稳妥地打通 **Win10 + RX 6750 GRE 12GB** 的实际可用路径（`torch-directml` 轻量微调 + `llama.cpp` Vulkan 本地推理聊天）。

---

## 2. 目标、非目标与反目标

### 目标
1. **macOS 零回归**：保留全部现有 `darwin/arm64` + `mlx-lm` 行为与单测，不改变 macOS 用户路径、依赖与性能。
2. **Windows 基础层完整跨平台**：完成路径、可执行文件探测、子进程树终止、凭证存储、Win32 硬件探测、错误翻译、`kb-venv` 路径适配及 `wails build -platform windows/amd64 -nsis` 打包脚本。
3. **统一 `Backend` 抽象 + Windows PyTorch 分档引擎**：
   - **N 卡（NVIDIA CUDA）**：完整支持 LoRA / DoRA / QLoRA（`bitsandbytes`）、`bf16`/`fp16` 自动判断与 `gradient_checkpointing`。
   - **I 卡（Intel Arc / Core Ultra XPU）**：默认开放 FP16/BF16 LoRA，QLoRA 标为实验性开关（按 `bitsandbytes` XPU 探测/实测开关）。
   - **A 卡（AMD Radeon / Ryzen AI）**：命中官方 Windows ROCm 支持列表（如 RX 7000/9000、Ryzen AI 等）且满足 OS 条件时推荐安装 AMD Windows ROCm wheel；未覆盖型号（如 **RX 6750 GRE `gfx1031` / RX 6000 系 / Win10**）提供 **`torch-directml` 轻量兜底**（默认开放 0.5B–3B 小模型 FP32/FP16 LoRA，弹出速度/算子风险提示与 WSL2/Ubuntu 说明）。
   - **纯 CPU 兜底**：无独显或用户主动选择时允许安装轻量化 CPU PyTorch（仅提示适合极小模型验证流程）。
4. **Windows 本地聊天与对比评测流畅可用**：优先托管 **`llama-server.exe`**（通过 Vulkan/CUDA/CPU 后端，在 RX 6750 GRE 上体验流畅），并可选使用 GGUF 或回退至轻量 `torch_server_helper.py`（未导出 GGUF 或未安装 `llama-server.exe` 时仍可跑 HF 模型 + LoRA 聊天）。
5. **标准 HF 模型与 GGUF 导出闭环**：为 Windows 补充标准 Hugging Face `safetensors` 推荐模型列表；Windows 端统一走 **HF 合并权重 → `convert_hf_to_gguf.py` → `llama-quantize.exe`** 导出 GGUF，并尽量复用训练 venv 中的 `torch` 节省磁盘空间。
6. **单测与交叉编译可验证**：在 macOS 开发机上可通过 Go 单元测试（含全套 Mock GPU 厂商探测测试）、Python 语法/协议测试及 `wails build -platform windows/amd64 -nsis` 完整验证。

### 非目标
- 不在本阶段接管/修改 macOS `mlx-lm` 训练或推理链路（不把 macOS 切到 PyTorch MPS）。
- 不内置社区非官方定制的 ROCm `rocBLAS` 二进制包（如 TheRock / `HSA_OVERRIDE_GFX_VERSION` 强制覆盖 `gfx1031`），不将其作为面向普通用户的一键安装选项。
- 不把数 GB 的 PyTorch wheel 打进 NSIS 安装包；仍坚持安装包轻量 + 应用内 `uv.exe` 按需安装。
- 不新增外部 CUDA Toolkit / Visual Studio / Python 系统安装依赖。
- 不修改现有 SQLite 业务表语义（除允许 `export_jobs.target_format` 写入 `"hf"` 以及 `training_runs` 兼容存放 JSON/YAML 配置快照外，无需破坏性迁移）。

### 反目标（即便技术上能跑也算失败）
- 在 UI 中向 RX 6000 系 / 老 A 卡 / DirectML 用户虚假承诺“完整支持 7B QLoRA”或隐藏速度/算子风险。
- 使用 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple` 直接覆盖 PyTorch 专有索引导致装成 CPU 版 `torch` 却显示 GPU 就绪。
- 取消任务或关闭应用时遗留孤儿 Python 训练子进程持续占用显存。
- 混合显卡笔记本（核显 + 独显）默认误选核显或把系统总内存当成 VRAM 估算导致必炸 OOM。

---

## 3. 约束条件（基于仓库实测）

1. **纯 Go 编译约束**：`go.mod` 使用 `modernc.org/sqlite`，无 `import "C"`；保持 `CGO_ENABLED=0`，确保 macOS 可直接交叉编译 `windows/amd64`。
2. **Windows 可执行文件判断坑**：`internal/env/uv.go` 的 `isExecutableFile` 当前检查 POSIX 权限位 `info.Mode().Perm()&0o111 != 0`，在 Windows 上 `.exe` 会恒返回 `false`，必须改用按平台实现（Windows 判断普通文件且扩展名为 `.exe`/`.cmd`/`.bat` 或 `.com`）。
3. **路径与保护目录坑**：`internal/config/paths.go` 中 `IsProtectedPath` 和 `IsSameOrAncestor`、`internal/env/env.go` 中 `existingAncestor` 均硬编码了 POSIX `"/"` 与 macOS 系统目录，需兼容盘符根（如 `C:\`）与大小写不敏感路径规范化。
4. **模型权重格式差异**：`internal/model/catalog.go` 目前全是 `mlx-community/*-4bit`，PyTorch 无法直接加载训练，Windows 必须展示标准 HF `safetensors` 推荐模型并隐藏「HF 转 MLX」入口。
5. **Windows 10 + RX 6750 GRE 12GB 约束**：`gfx1031` 不在 AMD 官方 Windows ROCm 支持列表内，且 Win10 缺少新版 WSL2 ROCm 所需系统挂钩；在该机器上验证训练路径时默认路由至 `torch-directml`，聊天/推理验证优先路由至 `llama-server.exe`（Vulkan）。
6. **包体积约束**：随包新增仅 `uv.exe`（压缩包约 15–24 MB）与几十 KB Python 辅助脚本；按需安装的训练 venv 解压后约为：CUDA 3–4.5 GB、XPU 2.5–3.5 GB、ROCm 4–6 GB、DirectML 1–1.8 GB、CPU 0.6–1.2 GB。

---

## 4. 方案选型（Approaches）

| 方案 | 做法 | 权衡 | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 A（已选）**：统一 `Backend` 抽象 + 轻量 `torch_*_helper.py` + 分档兜底（CUDA / XPU / ROCm / DirectML / CPU）+ Windows 聊天优先 `llama-server.exe` | macOS 保持 `mlx-lm`；Windows 用结构化 JSON 行协议封装 `transformers` + `peft` + `trl`，按探测结果分档装 venv 与开关能力；DirectML 明确标为轻量小模型 LoRA 兜底 | 依赖最轻、可控性与错误翻译最一致、结构化指标免正则脆断；可直接在 developer 的 Win10 + 6750 GRE 上真机验证 DirectML 与 Vulkan 聊天 | **采用**（已确认） |
| **方案 B**：稳妥三原生路径（仅 CUDA / XPU / 官方 ROCm，不接 `torch-directml`） | 未命中官方列表的老 A 卡仅提示 CPU 或切 WSL2 | 维护成本更低，但开发者自己的 RX 6750 GRE 12GB 无法用 GPU 跑通训练验证 | 放弃 |
| **方案 C**：托管 `LLaMA-Factory` CLI 作为 Windows 后端 | Go 生成 YAML 并调用 `llamafactory-cli train`，正则解析终端输出 | 内置算法多，但依赖庞大、终端日志解析脆弱、对 XPU/DirectML 设备选择与错误翻译难以精细控制 | 放弃 |
| **方案 D**：双端统一迁移到 PyTorch（移除 macOS MLX） | 连 macOS 也切到 PyTorch MPS | 牺牲现有 Apple Silicon MLX 速度、统一内存效率及已验证的完整回归测试 | 放弃 |

---

## 5. 架构与模块设计

### 5.1 平台基础层（`//go:build` 拆分）

| 模块 | 改造方案 |
| :--- | :--- |
| `internal/config/paths.go` | 抽 `paths_darwin.go` / `paths_windows.go`（或按 `runtime.GOOS` 保留 `PathsForHome` 测试兼容）：Windows 默认元目录与 `runtime/` 放 **`%LOCALAPPDATA%\MLXWorkbench`**（避免数 GB venv 进入漫游 `%APPDATA%`），`DefaultHFCacheDir` 用 `%USERPROFILE%\.cache\huggingface\hub`（同时尊重 `HF_HOME`）；`IsProtectedPath` 增加盘符根、`C:\Windows`、`C:\Program Files`、`C:\Program Files (x86)`、`C:\Users`；`IsSameOrAncestor` 使用 `filepath.Dir(cleanCand) == cleanCand` 判定根路径并兼容盘符大小写。 |
| `internal/config/keychain.go` | 拆出 `keychain_darwin.go`（保留现有 `security` CLI）与 `keychain_windows.go`（使用 Windows Credential Manager，优先通过轻量 `golang.org/x/sys/windows` 或 `cmdkey`/Win32 `CredReadW`/`CredWriteW`/`CredDeleteW` 调用，失败仍回退现有 `0600` 文件 `hf_token.json`；**优先零新增 Go 依赖直接调 `advapi32.dll`**）。 |
| `internal/task/process.go` | 拆出 `process_unix.go`（保留现有 `Setpgid` + `SIGINT/SIGTERM/SIGKILL`）与 `process_windows.go`：使用 **`CREATE_NEW_PROCESS_GROUP` + Windows Job Object（`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`）**，取消时调用 `TerminateJobObject`（兜底 `taskkill /T /F /PID <pid>`），确保退出应用或停止任务时无孤儿 Python/GPU 进程残留。 |
| `internal/sysmon/sysmon.go` | 拆出 `sysmon_darwin.go`（保留现有 `sysctl`/`vm_stat`/`Statfs`）与 `sysmon_windows.go`：通过 `kernel32.dll` 调用 `GlobalMemoryStatusEx` 与 `GetDiskFreeSpaceExW`；`Snapshot` 新增可选 `GPUs []GPUInfo` 与 `OSVersion string`。 |
| `internal/env/platform_*.go` | 抽出跨平台工具函数：`VenvPythonPath(venvDir)`（Unix `bin/python`，Windows `Scripts\python.exe`）、`IsExecutableFile(path)`（Windows 判断常规文件与可执行扩展名）、`ResolveBundledUV(exePath)`（Windows 检查 `<exeDir>\resources\bin\uv.exe` 与 `<exeDir>\uv.exe`）、`ExistingAncestor(path)`（Windows 回退卷根如 `C:\`）。 |
| `internal/env/llamacpp.go` | 扩展 `FindLlamaCPP`（同时探测 **`llama-quantize.exe`、`llama-server.exe`、`convert_hf_to_gguf.py`**）：优先级为 `customDir → 应用 runtime/gguf-tools/（Windows 自动下载目录） → PATH → 常见 Windows 目录（winget/LocalAppData/Program Files） → Homebrew 前缀（Unix）`。 |
| `internal/errorsx/errorsx.go` | 新增/细分错误码与按平台提示文案：保留 macOS Apple Silicon 文案；Windows 端不再误报 `reArchBad`（`x86_64` 合法），新增 **CUDA/VRAM OOM**、**ROCm/DirectML 算子不支持或驱动版本不匹配**、**Windows DLL 缺失**、**`llama.cpp` Windows 安装提示**及 **端口占用 `WSAEADDRINUSE` / `10048`**。 |

### 5.2 GPU 探测与分档能力矩阵（`internal/env/gpu.go`）

新增纯数据结构与可注入探测逻辑（便于在 macOS 上完整 Mock 所有显卡场景）：

- **GPU 候选结构体 `GPUInfo`**：
  - `Index`, `Name`, `Vendor`（`nvidia` / `intel` / `amd` / `apple` / `unknown`）, `VRAMBytes`, `IsDiscrete`, `DriverVersion`, `ArchTag`（如 `gfx1031`、`gfx1100`）, `CUDAVersion`, `RecommendedProvider`（`cuda` / `xpu` / `rocm` / `directml` / `cpu`）。
- **Windows 探测策略（多路融合、按可靠性排序，全部带超时防卡死）**：
  1. **NVIDIA**：若存在 `nvidia-smi`（`PATH` 或 `%SystemRoot%\System32\nvidia-smi.exe` / `Program Files\NVIDIA Corporation\NVSMI`），解析 GPU 名称、总显存、驱动版本与支持的最高 CUDA 版本。
  2. **AMD / Intel / 全量适配器**：通过 PowerShell `Get-CimInstance Win32_VideoController`（注意避开 32 位 `AdapterRAM` 4GB 溢出——优先读取注册表 `HardwareInformation.qwMemorySize` 或对 `nvidia-smi`/DXGI 补全显存，若某适配器仅能获得 4GB 上限则标注 `VRAMUncertain` 并提示用户手动确认）收集全部显卡列表、驱动版本与 PnP Device ID（识别 `VEN_10DE` / `VEN_8086` / `VEN_1002`）。
  3. **多卡默认选择规则**：优先独显 → 厂商优先级 `nvidia > amd(官方ROCm命中) > intel(Arc独显) > amd(DirectML) > intel(核显) > cpu`；同时把完整 `gpu_candidates` 暴露给前端，允许用户在设置/向导里手动切换。
- **AMD 官方 Windows ROCm 命中判断（保守白名单）**：
  - 维护显式、易更新的配置表（匹配 `Win11` 且 GPU 型号命中 RX 7000/9000 指定型号或 Ryzen AI 300/Max 等官方支持列表）。
  - **RX 6750 GRE 12GB（`gfx1031`）与所有 Win10 机器**不命中官方 Windows ROCm 白名单，自动推荐 **`directml`**，并附带 `provider_note` 提示“该卡/系统不在 AMD 官方 Windows ROCm 支持列表内，已切换为 DirectML 轻量兜底（建议用于 0.5B–3B 小模型 LoRA；大训练建议使用 Ubuntu 双系统原生 ROCm）”。
- **能力开关 `BackendCapabilities`**：
  ```json
  {
    "backend": "torch",
    "provider": "directml",
    "supports_lora": true,
    "supports_dora": false,
    "supports_qlora": false,
    "supports_bf16": false,
    "supports_fp16": true,
    "supports_convert_mlx": false,
    "supports_native_gguf": false,
    "max_recommended_params_b": 3,
    "warnings": ["..."]
  }
  ```
  各 Provider 默认能力矩阵：
  - `mlx`（macOS）：全能力同现状。
  - `cuda`：`lora=true`, `dora=true`, `qlora=true`, `bf16`（视探测计算能力 >= 8.0 或 runtime 探测）, `fp16=true`。
  - `xpu`：`lora=true`, `dora=false`（初版保守关闭）, `qlora=false`（留实验开关字段 `qlora_experimental`）, `bf16=true`, `fp16=true`。
  - `rocm`：`lora=true`, `dora=false`, `qlora=false`（留实验开关）, `bf16=true`, `fp16=true`。
  - `directml`：`lora=true`, `dora=false`, `qlora=false`, `bf16=false`, `fp16=true`（运行时若报 fp16 算子不支持自动回退 `fp32` 并日志告警）, `max_recommended_params_b=3`。
  - `cpu`：`lora=true`, `dora=false`, `qlora=false`, `bf16=false`, `fp16=false`, `max_recommended_params_b=1.5`。
- **`env.Status` 向后兼容扩展**：保留全部既有 JSON 字段（`mlx_venv_ready`, `mlx_version`, `mlx_lm_version`, `memory_tier` 等），新增：`platform`, `backend`, `provider`, `os_version`, `gpu_candidates`, `selected_gpu`, `vram_gb`, `runtime_venv_ready`, `torch_version`, `provider_install_hint`, `llama_server_path`, `capabilities`。macOS 上 `runtime_venv_ready` 镜像 `mlx_venv_ready`；Windows 上 `ArchSupported` 在 `windows/amd64` 下为 `true`（放开旧 `darwin && arm64` 限制）。
- **设置持久化 (`internal/config/settings.go`)**：新增可选字段 `PreferredProvider`（空串=自动推荐）、`PreferredGPUIndex`（默认 -1=自动选择）、`ExperimentalQLoRA`（默认 `false`）、`PyTorchIndexURL`（留空=按 Provider 默认源，允许用户填自定义镜像源覆盖）。

### 5.3 运行时虚拟环境安装与镜像源策略（`internal/env/uv.go`）

- **目录策略**：
  - macOS 继续使用 `runtime/mlx-venv`、`runtime/gguf-venv`、`runtime/kb-venv`（完全不动）。
  - Windows 使用 `runtime/torch-venv`（安装时记录 `provider_state.json` 保存当前 venv 对应的 `provider` 与 `torch_version`，用户切换 N/I/A/DirectML 时提示重装或重建）与 `runtime/kb-venv`（ONNX CPU，开箱即跨平台）。
  - **Windows GGUF 复用与 `convert_hf_to_gguf.py` 获取（已确认 2.A）**：官方 `llama.cpp` Windows zip 与 `winget` 包仅含二进制/DLL，不含 `convert_hf_to_gguf.py`。Windows 端导出 GGUF 时**默认复用 `runtime/torch-venv`**，点击“补齐 GGUF 转换依赖”时：
    1. 向 `torch-venv` 安装与脚本版本对齐的锁定版本 `gguf` 以及 `sentencepiece`, `protobuf`, `numpy`（避免重复下载第二份数 GB 的 PyTorch）；
    2. 从固定版本 tag/commit（支持失败重试与自定义目录覆盖）自动下载 `convert_hf_to_gguf.py`（及必要 companion 模块，若该版本依赖）至 `runtime/gguf-tools/`，免去用户安装 `git` 或手动克隆仓库。macOS 继续维持独立 `gguf-venv`。
- **PyTorch Wheel 索引矩阵（避开清华源覆盖坑）**：
  - 通用纯 Python 包（`transformers`, `peft`, `trl`, `datasets`, `accelerate`, `pyyaml`, `huggingface_hub`, `safetensors`, `tqdm`）继续尊重用户的 `pypi_mirror`（`tsinghua` 或官方）。
  - **`torch` 本体及硬件扩展**使用独立安装步骤或 `--index-url` + `--extra-index-url` + `--index-strategy unsafe-best-match`（或更稳妥地**分两步 `uv pip install`**：第 1 步只从官方/用户指定的专有源装 `torch` 与硬件包，第 2 步从 `pypi_mirror` 装 HF 生态并锁定不覆盖已装 `torch`——用 `--no-deps` 或 constraints 文件 / 显式版本约束防止 `pip` 把 GPU 版 `torch` 降级覆盖成 CPU 版）：
    - `cuda`：先装 `torch`（`https://download.pytorch.org/whl/cu124` 或按探测驱动选择 `cu126` / `cu128`），再装 `bitsandbytes` + HF 生态。
    - `xpu`：先装 `torch`（`https://download.pytorch.org/whl/xpu`），再装 HF 生态。
    - `rocm`：使用 AMD 官方 Windows ROCm wheel 仓库 URL（并在设置中支持用户覆写，避免上游版本号变动锁死）。
    - `directml`：安装 `torch-directml`（其依赖会拉取匹配的 `torch` CPU 基座，再装兼容版本 HF 生态且用 constraint 保护 `torch` 版本不被升级破坏 `torch-directml` ABI）。
    - `cpu`：安装 `https://download.pytorch.org/whl/cpu` 的 `torch` + HF 生态。
  - **磁盘预检与体积提示**：安装前根据 Provider 预估所需磁盘空间（CUDA 6GB / XPU 5GB / ROCm 8GB / DirectML 3GB / CPU 2GB），不足时提前拦截提示。

### 5.4 Python `torch` 后端脚本与统一 JSON 行事件协议

新增内嵌脚本（通过 `python/embed.go` 的 `//go:embed *.py` 自动同步到 `%LOCALAPPDATA%\MLXWorkbench\scripts\`）：

1. **`runtime_probe.py`（向后兼容扩展）**
   - 保留原有 `python_version`, `arch`, `mlx_version`, `mlx_lm_version`, `hf_hub_version`, `transformers_version`。
   - 新增：`torch_version`, `cuda_available`, `xpu_available`, `dml_available`, `rocm_version`, `bitsandbytes_version`, `peft_version`, `trl_version`, `gguf_version`, `device_name`, `backend_error`（所有 `import` 均按需 try/except，macOS 探测毫秒级完成且不会误加载 `torch`）。
2. **`torch_train_helper.py`**
   - 入口：`python torch_train_helper.py --config <train_config.json>`（由 Go 生成 JSON 配置，包含模型路径、数据集目录 `train.jsonl`/`valid.jsonl`、模式 `lora`/`dora`/`qlora`、provider、设备索引、精度偏好、超参数、输出目录 `adapter_dir`、可选 `resume_from_checkpoint`）。
   - **关键训练实现约束**：
     - 复用现有数据集格式（`messages` / `text` / `prompt_completion`）与 tokenizer chat template 预处理逻辑，支持 `mask_prompt`。
     - `directml` 模式强制：禁用 `bf16`、`torch.compile`、`bitsandbytes`、8-bit optimizer；使用标准 `AdamW`；先尝试 `fp16` 并在遇到 DirectML 不支持的算子/类型异常时允许配置回退 `fp32`；默认强制开启 `gradient_checkpointing` 与 `use_cache=False`；使用标准 `peft` + 自定义简洁 PyTorch 训练循环或 `trl` 兼容参数（**避免 `Trainer` 默认调用某些 DirectML 不支持的 pin_memory / fused optimizer / fp16 scaler 路径**）。
     - `xpu` / `rocm` 模式：禁用 `pin_memory` 问题选项、关闭 `torch.compile`，默认 `bf16`（不支持时降级 `fp16`）。
     - `cuda` 模式：`qlora` 使用 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", ...)`；`dora` 使用 `LoraConfig(use_dora=True, ...)`。
   - **检查点布局与分叉续训兼容**：
     - 每 `save_every` 步保存 `adapter_dir/checkpoints/step-<N>/`（内含 `adapter_config.json` + `adapter_model.safetensors`）。
     - 训练结束将最终（或最新）适配器同步一份至 `adapter_dir/` 根目录（`adapter_config.json` + `adapter_model.safetensors`）。
     - Go 侧 `internal/adapter` 与 `internal/train` 同步识别 MLX（`adapters.safetensors` / `<N>_adapters.safetensors`）与 PEFT（`adapter_model.safetensors` / `checkpoints/step-<N>/`）两种布局；分叉续训时同样创建全新 `runID` 与 `adapter_dir`，加载父 checkpoint 初始化，绝不覆盖父目录。
   - **结构化事件输出（stdout 每行一条 JSON）**：
     - `{"event":"init","provider":"directml","device":"...","dtype":"float32","trainable_params":...}`
     - `{"event":"metric","kind":"train","iter":10,"loss":1.842,"lr":0.0001,"tok_per_sec":42.5,"peak_mem_gb":4.1}`
     - `{"event":"metric","kind":"val","iter":50,"val_loss":1.651}`
     - `{"event":"saved","step":50,"path":"..."}`
     - `{"event":"done","final_iter":200,"best_val_loss":1.52}`
     - `{"event":"error","code":"...","message":"..."}`
     - 停止训练**维持现有 `ctx` 取消语义**：Windows 端由 Job Object `TerminateJobObject`（兜底 `taskkill /T /F /PID <pid>`）直接终止进程树，保留最近一次 `save_every` 保存的检查点，不重构 `internal/task` 通用 stdin 管道。
3. **`torch_fuse_helper.py`**
   - 使用 `AutoModelForCausalLM.from_pretrained`（CPU 或目标设备，优先低内存 `float16`/`bfloat16`）+ `PeftModel.from_pretrained` + `merge_and_unload()` 合并并 `save_pretrained` 为标准 HF `safetensors`（同时拷贝 tokenizer 文件）。
4. **`torch_compare_helper.py`**（或在 `compare_helper.py` 中通过 `--backend=mlx|torch` 分流）
   - 保持现有对比评测两阶段顺序释放显存的语义（先起进程跑基座输出 JSON，退出释放显存后再跑基座 + LoRA）。
5. **`torch_server_helper.py`（Windows 聊天兜底）**
   - 轻量 OpenAI 兼容 HTTP 服务（Python 标准库 `http.server` + 流式 SSE，无需新增 `fastapi`/`uvicorn` 重量依赖），支持挂载可选 PEFT Adapter、`/v1/models` 与 `/v1/chat/completions`（流式 + `<think>` 透传）。

### 5.5 业务服务适配（Go）

- **`internal/train`**：
  - `RunConfig` 增加 `Provider`、`DType`（`auto`/`fp32`/`fp16`/`bf16`）可选字段；新增 `Backend` 路由（macOS 走现有 `mlx_lm lora -c` + `ParseMetricLine`；Windows 走 `torch_train_helper.py` + `ParseJSONEventLine`）。
  - `EstimateMemory` 在 Windows 上以 **目标 GPU VRAM（`vram_gb`）** 作为分母（不再用系统总内存），DirectML/FP32 模式下提高激活/优化器显存估算系数；未拿到确切 VRAM 时给出保守估算与警告。
- **`internal/model`**：
  - `catalog.go` 增加 `hfDefaultPresets`（标准 HF `safetensors` 推荐模型：`Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-1.5B-Instruct`、`Qwen/Qwen2.5-3B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`、`meta-llama/Llama-3.2-1B-Instruct`、`meta-llama/Llama-3.2-3B-Instruct` 等，标注 `Backend`/`MinVRAMGB`），`ModelPresets()` 根据当前平台/后端返回对应清单。
  - `scanner.go` 识别模型格式字段 `Format`（`mlx` / `hf` / `gguf`），便于前端阻止用户误拿 `mlx-community/*-4bit` 在 Windows 上启动训练。
  - `StartConvert` 在 Windows 下返回友好不支持提示（前端同时隐藏该 Tab）。
- **`internal/adapter`**：
  - 兼容扫描 MLX 与 PEFT 两种 checkpoint 布局；`StartFuse` 在 Windows 下路由至 `torch_fuse_helper.py`，`export_jobs.target_format` 记为 `"hf"`，合并产物 `source="fused"`、`format="hf"`；`StartCompare` 按后端路由 `compare_helper.py --backend=torch`。
- **`internal/export`**：
  - `planner.go` 在 Windows 下禁用 `RouteNativeF16`（始终走 `RouteLlamaCPP`）；`NeedsGGUFVenv` 在 Windows 下改为检测 `torch-venv` 是否已含 `gguf`/`sentencepiece`/`protobuf`。
  - `service.go` 在 Windows 下若挂载了 Adapter 则调用 `torch_fuse_helper.py` 生成临时 FP16 HF 目录；未挂载 Adapter 且基座已是 HF 非量化权重则直接跳过 fuse 传入 `convert_hf_to_gguf.py`，随后按需调 `llama-quantize.exe`。
- **`internal/server`（API 与聊天，已确认 1.A）**：
  - 保持 `models` 表仅存包含 `config.json` + `*.safetensors` 的目录型模型，不在 `models` 表混入单文件 `.gguf`。
  - `ServerConfig` 扩展可选 `GGUFPath` 字段（与 `ModelID` 二选一）：
    1. **优先 `llama-server.exe`**（当指定 `GGUFPath` 且已探测到 `llama-server.exe` 时）：性能最佳（在 RX 6750 GRE 上走 Vulkan），自动传 `--host 127.0.0.1 --port <free> -m <gguf> -ngl <layers>`；**若同时传入了 `AdapterID`，服务端直接拦截并返回明确提示**（“GGUF 格式暂不支持直接挂载 PEFT LoRA，请先融合后再导出 GGUF”）。
    2. **回退 `torch_server_helper.py`**（当指定 HF 目录型 `ModelID` / 可挂载 LoRA 尚未导出 GGUF，或未安装 `llama-server.exe` 时）：确保 Windows 用户训练完能立刻在聊天页测 LoRA 效果，复用现有本地鉴权反向代理、`<think>` 解析与知识库 RAG 注入。
  - 若指定 `GGUFPath` 但未探测到 `llama-server.exe`，返回清晰缺失提示（引导安装或指定 `llama.cpp` 目录），不会错误回退给 `torch_server_helper.py`。

### 5.6 前端 UI 适配（`frontend/src/`）

最小化修改，主要做**后端能力驱动文案与显隐**：
- `stores/env.ts` & `lib/workbench.ts`：补全 `Status` 新增字段的 TypeScript 类型，导出 `runtimeReady`、`backend`、`provider`、`capabilities`、`vramGB`。
- `OnboardingWizard.vue` & `SettingsView.vue`：
  - 将写死的 `mlx-venv` / `Apple Silicon` 文案按 `backend === 'mlx'` 动态切换（Windows 显示“独立 PyTorch 训练环境 `torch-venv`”）。
  - 增加 **加速设备（GPU）与后端档位选择器**（展示探测到的 N/I/A/核显列表、显存、推荐 Provider 与体积提示，并高亮 DirectML 风险说明 / 实验性 QLoRA 开关）。
  - 展示 `llama-server` 探测状态与可选自定义路径；PyTorch 源覆盖输入框（可选，方便国内用户填写镜像）。
- `ModelsView.vue`：Windows 隐藏「HF 转 MLX」Tab，推荐模型与搜索占位提示改为标准 HF `safetensors` 模型，并对误导入的 MLX 模型标出“仅 macOS MLX 可训练”标签。
- `TrainView.vue` & `MemoryMeter.vue`：按 `capabilities` 动态灰掉/隐藏不支持的 `DoRA`/`QLoRA`/`bf16` 并显示原因；Windows 上 `MemoryMeter` 显示“显存（VRAM）”而非“统一内存”，DirectML 模式显示 0.5B–3B 推荐提醒。
- `AdaptersView.vue` & `ExportView.vue`：按后端切换文案（“融合为独立 HF 模型” / “复用 `torch-venv` 并自动下载 `convert_hf_to_gguf.py`”），Windows 默认只展示 `llama.cpp` 通用导出路径。
- `ApiChatView.vue`（已确认 1.A）：在模型选择区增加「目录模型 / GGUF 文件（含导出记录快捷选择）」切换；选中 GGUF 时隐藏并清空 LoRA Adapter 下拉项，同时显示提示“GGUF 模型需先融合再导出，不支持动态挂载 PEFT LoRA”。
- `App.vue`：顶栏提示与标题副文案随后端动态适配。

### 5.7 Windows 打包（`scripts/package-windows.sh`）

- 新增与 `scripts/package-dmg.sh` 对齐的脚本（不改动 `package-dmg.sh`）：
  1. 检查 `packaging-bin/windows/uv.exe`（或 `UV_WIN_BIN` 环境变量）。
  2. 执行 `CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean`（已确认 3.A：保持安装包轻量，Win10 若缺 WebView2 则在安装时联网引导下载 Evergreen 运行时；文档中注明首次安装需联网）。
  3. 通过 Wails `build/windows/installer/project.nsi`（按需补齐模板）将 `uv.exe` 与 `THIRD_PARTY_NOTICES.md`、`README.md` 随安装包释放至 `<installDir>\resources\bin\uv.exe` 与安装根目录，产出 `build/bin/mlx-workbench-amd64-installer.exe`。
- 同步更新 `README.md` 与 `THIRD_PARTY_NOTICES.md`（补充 Windows 构建说明、DirectML/PyTorch/llama.cpp 开源声明）。

---

## 6. 留给实施者的细节（Builder's Calls）

- `keychain_windows.go` 直接使用 `golang.org/x/sys/windows`（已在 `go.mod` indirect 依赖中）或 `syscall.NewLazyDLL("advapi32.dll")` 调用 `CredReadW` / `CredWriteW` / `CredDeleteW`，避免引入新第三方库。
- `torch_train_helper.py` 对 `directml` 的具体训练循环写法（原生 PyTorch 循环 vs `transformers.Trainer` 参数组合），以简洁、零隐式 CUDA 假设、稳定输出 JSON 指标事件为准。
- Windows GPU 探测的具体 PowerShell JSON 解析容错、AMD 官方 ROCm 支持列表正则表达式覆盖范围（保守优先，宁可归入 `directml` 也不误判不可用的 `rocm`）。
- PyTorch 各个专有索引 URL 设为集中常量表并允许用户通过设置覆写，不分散硬编码在多个文件里。
- `torch_train_helper.py` 对 `lora` / `dora` / `qlora` 与 `max_seq_length` / `mask_prompt` 的字段命名以对齐现有 `train.RunConfig` 为准。

---

## 7. 测试与验证策略

1. **macOS 开发机（本次交付必过）**：
   - `go vet ./...`、`go test -race ./...`（含新增 GPU 探测 Mock 测试、Windows 路径/保护目录测试、能力矩阵测试、JSON 事件解析测试、PEFT checkpoint 扫描测试、export 复用 venv 测试、无回归 macOS 测试）。
   - `GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go test -c ./...` 验证全部包与单测可针对 Windows 编译通过。
   - Python 脚本语法与无 GPU 依赖的协议单测（`python3 -m py_compile python/*.py` + Mock 配置/事件/checkpoint 校验测试）。
   - `pnpm --dir frontend exec vue-tsc --noEmit`、`pnpm --dir frontend build`。
   - `CGO_ENABLED=0 wails build -platform windows/amd64`（若提供 `uv.exe` 则同时验证 `-nsis` 完整安装器生成；否则验证 NSIS 编译流程与缺失提示）。
2. **开发者真机验证（Win10 + RX 6750 GRE 12GB）**：
   - 安装器启动、WebView2 渲染、目录落盘 `%LOCALAPPDATA%\MLXWorkbench`。
   - GPU 探测识别出 RX 6750 GRE 12GB，自动推荐 `directml` 并展示风险提示。
   - `uv.exe` 自动安装 `torch-directml` 依赖与 `kb-venv`。
   - 拉取 `Qwen/Qwen2.5-0.5B-Instruct`（标准 HF 权重）并跑通轻量 LoRA 微调、Loss 曲线实时刷新、手动停止无残留进程。
   - 合并导出 HF 权重 → 转 GGUF → 托管 `llama-server.exe`（Vulkan）流式聊天验证（及无 `llama-server.exe` 时回退 `torch_server_helper.py`）。
3. **发版前可选云端冒烟**：租用按小时计费的 Windows NVIDIA RTX 云主机验证 `cuda` + `bitsandbytes` QLoRA 全链路；Intel Arc / RX 7000 如有机器再补测。
