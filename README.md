<p align="center">
  <img src="./build/appicon.png" alt="TuneDesk" width="88" />
</p>

<h1 align="center">TuneDesk</h1>

面向 **Apple Silicon（`darwin/arm64`）** 与 **Windows 64 位（`windows/amd64`）** 的桌面级微调工作台（macOS 使用 `mlx-lm`，Windows 使用按显卡分档的 PyTorch 后端与 `llama-server.exe` 推理路由），基于 **Wails v2 + Go + Vue 3** 构建，开箱支持国内镜像与独立 Python 环境隔离，覆盖从模型下载、数据准备、LoRA / QLoRA / DoRA 微调到 GGUF 导出与本地 OpenAI 兼容服务测试的完整流程。

---

## 界面预览

> 以下截图基于虚构演示数据在 `1280×800` Retina 视口下截取。

### 模型下载与库
自动识别本地 LLM / ASR / TTS 能力与原生 F16 GGUF 兼容状态，支持国内镜像下载与量化转换。
![模型下载与库](./docs/images/models.png)

### 微调训练与 Loss 曲线
提供内存安全档位预设、峰值内存估算、实时训练/验证双 Loss 曲线与 Checkpoint 续训。
![微调训练与 Loss 曲线](./docs/images/train.png)

### 知识库（本地 RAG）
纯 Go 中文二元 BM25 与 `fastembed` + `BAAI/bge-small-zh-v1.5` 语义向量 RRF 混合检索。
![知识库](./docs/images/kb.png)

### 语音工具（本地 ASR / TTS 与实时麦克风）
独立虚拟环境隔离运行 `faster-whisper`、本地 **Qwen3-ASR / Qwen3-TTS** 与纯本地实时麦克风流式转写。
![语音工具](./docs/images/voice.png)

### API 与聊天
托管本地 OpenAI 兼容推理服务，支持流式对话、深度思考折叠与知识库引用来源展示。
![API 与聊天](./docs/images/chat.png)

---

## 核心功能模块

1. **模型下载与库**：通过镜像下载 Hugging Face 模型、多根目录扫描本地缓存、一键量化/转换并查看模型规格。
2. **训练数据**：JSONL 格式校验、训练/验证集切分、基于 Tokenizer 的对话模板预览，以及 `pending.jsonl` 聊天回流数据的版本化合并。
3. **知识库（本地 RAG）**：多知识库管理、TXT / MD / CSV / JSON / JSONL 纯 Go 导入切片（可选装轻量 CPU 组件解锁 PDF / DOCX 提取）、纯 Go 中文二元 **BM25** 与 **`fastembed` + `BAAI/bge-small-zh-v1.5` 语义向量 RRF 混合检索**（缺环境时自动降级 BM25，支持一键安装/下载与补建向量）以及在线检索测试。
4. **微调训练**：支持 **LoRA / DoRA / QLoRA** 与按统一内存分档的「保守 / 均衡 / 质量」预设、峰值内存风险估算、实时 Loss 曲线、日志追踪及基于历史 Checkpoint 的分叉续训。
5. **LoRA 管理**：统一管理训练产出的 Adapter，支持底座与 LoRA 顺序对比评测，以及一键 MLX fuse 融合导出权重。
6. **导出 GGUF**：自动根据模型架构与目标量化格式在 `mlx_lm.fuse --export-gguf` 与 `llama.cpp` 双路径间路由，导出前执行磁盘峰值空间预检，自动清理临时文件并生成 Ollama `Modelfile`。
7. **API 与聊天**：托管本地 `mlx_lm.server`、带 API Key 鉴权的 SSE 代理、流式对话与 `<think>` 推理折叠展示、内置聊天可选挂载知识库并展示可折叠引用来源（不拦截外部 `/v1/chat/completions` 代理），并支持将优质对话回流至训练集。
8. **环境设置**：内置 `uv` 引导与三虚拟环境隔离（`mlx-venv`、`gguf-venv`、`kb-venv`）、国内 `hf-mirror` 与清华 PyPI 源切换、macOS 钥匙串（Keychain）安全存储 Token、自定义目录及 `llama.cpp` 探测。

---

## 环境要求

- **运行环境**：Apple Silicon Mac（M1 / M2 / M3 / M4，`arm64`），推荐 16 GB 及以上统一内存。
- **开发环境**：
  - Go `1.27`（见 `go.mod`）
  - Node.js 与 `pnpm`
  - Wails CLI v2（`wails`）
- **打包 `.dmg` 额外要求（macOS）**：
  - macOS 自带的 `hdiutil`
  - 提前准备好的 `darwin/arm64` 架构 `uv` 二进制文件
- **Windows 运行要求（`windows/amd64`）**：
  - Windows 10（64 位）或 Windows 11，只需安装对应显卡官方驱动，**无需提前安装系统 Python、CUDA Toolkit 或 Visual Studio**。
  - **WebView2 运行时**：安装包使用 Wails `-webview2 download` 嵌入在线引导程序；Windows 11 默认自带 WebView2，若 Windows 10 目标机未安装 WebView2，**首次安装时需要联网**自动下载 Evergreen 运行时。
- **构建/打包 Windows NSIS 安装包额外要求**：
  - NSIS 编译器 `makensis`（macOS 可执行 `brew install makensis`）
  - 提前准备好的 `windows/amd64` 架构 `uv.exe`（见下文打包步骤）

---

## 开发环境运行与验证

```bash
# 1. 安装前端依赖
pnpm --dir frontend install

# 2. 启动桌面端热重载开发模式
wails dev

# 3. 后端静态检查与竞态测试
go vet ./...
go test -race ./...

# 4. 前端类型检查与生产构建
pnpm --dir frontend exec vue-tsc --noEmit
pnpm --dir frontend build

# 5. 仅构建 macOS arm64 .app（Wails 实际产出 build/bin/mlx-workbench.app，可执行文件为 Contents/MacOS/TuneDesk）
wails build -platform darwin/arm64
```

---

## `.dmg` 打包步骤

1. **准备 `uv`（`darwin/arm64`）二进制文件**

   打包脚本不会自动联网下载。请先从 Astral GitHub Releases（`https://github.com/astral-sh/uv/releases`）下载官方 `uv-aarch64-apple-darwin.tar.gz`，解压至 `packaging-bin/uv` 并赋予执行权限：

   ```bash
   mkdir -p packaging-bin
   tar -xzf /path/to/uv-aarch64-apple-darwin.tar.gz -C packaging-bin --strip-components=1
   chmod +x packaging-bin/uv
   ```

   也可通过 `UV_BIN` 环境变量直接指定本机已有的 `arm64` `uv` 二进制路径（正式对外分发建议使用官方 standalone release 包，避免携带本机包管理器差异）。

2. **执行打包脚本**

   ```bash
   ./scripts/package-dmg.sh
   # 或自定义 uv 路径
   UV_BIN=/path/to/uv ./scripts/package-dmg.sh
   ```

   脚本会依次完成：
   - `wails build -platform darwin/arm64 -clean`（产物为 `build/bin/mlx-workbench.app`，内部可执行文件为 `Contents/MacOS/TuneDesk`）
   - 复制 `uv` 到 `build/bin/mlx-workbench.app/Contents/Resources/bin/uv` 并 `chmod +x`
   - 复制 `THIRD_PARTY_NOTICES.md` 到 `.app/Contents/Resources/` 与 DMG 根目录
   - 在暂存目录中将 `.app` 命名为 `TuneDesk.app`，并附带 `/Applications` 快捷链接、`THIRD_PARTY_NOTICES.md` 与 `README.md`，生成压缩镜像 `build/bin/MLX-Workbench-arm64.dmg`

3. **可选：Developer ID 代码签名**

   未设置 `CODESIGN_IDENTITY` 时，脚本会在注入 `uv` 与 `THIRD_PARTY_NOTICES.md` 后自动执行本地 ad-hoc 重签（`codesign --force --sign -`）并校验完整性，但仍属于未公证包。若已配置苹果开发者证书，可通过 `CODESIGN_IDENTITY` 开启正式签名钩子（会先签内置 `uv`，再签 `.app`）：

   ```bash
   CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" ./scripts/package-dmg.sh
   ```

---

## 未公证 macOS 应用首次打开指引

如果安装的是未经过 Apple Developer ID 签名与公证的 `.dmg` 包，macOS Gatekeeper 会在首次启动时提示“无法验证开发者”或“已损坏”。将 **TuneDesk.app** 拖入「应用程序（`/Applications`）」后，按以下任一方式打开：

- **方式一（界面操作）**：
  1. 在「访达」中打开 `/Applications`，对 **TuneDesk.app** 按住 `Control` 点击（或右键）→ 选择「打开」。
  2. 在确认弹窗中再次点击「打开」。
  3. 若 macOS 仍拦截，请前往「系统设置 → 隐私与安全性」，在页面下方找到拦截提示并点击「仍要打开」。
- **方式二（终端移除隔离属性）**：
  ```bash
  xattr -dr com.apple.quarantine "/Applications/TuneDesk.app"
  ```

---

## 按需安装 `llama.cpp`（用于通用 GGUF 导出）

- 原生支持导出的模型架构可直接走 `mlx_lm.fuse --export-gguf` 路径，无需 `llama.cpp`。
- 当需要转换非原生架构或导出 `Q4_K_M`、`Q5_K_M`、`Q8_0` 等量化格式时，会启用 `llama.cpp` 通用转换路径：
  1. 通过 Homebrew 安装：
     ```bash
     brew install llama.cpp
     ```
     应用会按 **自定义目录 → `PATH` → `/opt/homebrew` / `/usr/local`** 的顺序自动探测 `llama-quantize` 与 `convert_hf_to_gguf.py`。
  2. 在应用内进入「环境设置」，点击安装独立 **GGUF 转换环境（`gguf-venv`）**。该环境与微调所用的 `mlx-venv` 完全隔离，不会互相覆盖或破坏依赖版本。

---

## 16 GB Apple Silicon 使用建议

- **推荐模型与微调方式**：优先选择 **4-bit / 8-bit 量化底座** 搭配 **QLoRA** 微调 **0.5B–8B** 参数量模型（例如 7B 4-bit 在「均衡」档位并开启梯度检查点 `grad_checkpoint` 时，预计峰值统一内存约 70%）。
- **16 GB 内存档位预设参考**（见 `internal/train/config.go`）：

  | 预设档位 | `batch_size` | `max_seq_length` | `num_layers` | `lora_rank` | `learning_rate` | 适用场景 |
  | --- | :---: | :---: | :---: | :---: | :---: | --- |
  | 保守（`conservative`） | `1` | `1024` | `8` | `8` | `1e-5` | 同时运行浏览器/IDE 或长训练稳定优先 |
  | 均衡（`balanced`） | `1` | `2048` | `16` | `8` | `1e-5` | 16 GB 日常默认推荐档位 |
  | 质量（`quality`） | `1` | `2048` | `24` | `16` | `2e-5` | 追求更高拟合能力，建议关闭重型后台应用 |

- **训练 / 推理互斥保护**：为避免统一内存被并发打爆，工作台对微调训练、推理服务、融合与导出等重型任务实施互斥保护。启动冲突任务时会弹窗提示并允许安全停止当前任务。
- **国内镜像与凭据安全**：
  - 默认 `HF_ENDPOINT`：`https://hf-mirror.com`
  - 默认 PyPI 镜像：清华源（`https://pypi.tuna.tsinghua.edu.cn/simple`）
  - 可在「环境设置」中切换官方源或自定义 `UV_PYTHON_INSTALL_MIRROR`；Hugging Face Token 存储在 macOS 钥匙串（Keychain）中，不以明文写入 `settings.json`。
- **数据目录与升级不丢数据**：
  - 固定元目录：`~/Library/Application Support/MLXWorkbench/`
    - `app.db`（任务、数据集、知识库、训练记录、导出与聊天元数据）
    - `settings.json`（应用设置）
    - `scripts/`（随应用同步的辅助 Python 脚本）
    - `runtime/mlx-venv/`、`runtime/gguf-venv/` 与 `runtime/kb-venv/`（三独立虚拟环境，互不干扰）
    - `runtime/kb-models/`（按需下载的本地语义向量模型 `BAAI/bge-small-zh-v1.5`）
  - 默认产物根目录：`~/Library/Application Support/MLXWorkbench/artifacts/`（含 `datasets/`、`runs/`、`adapters/`、`exports/`，可在「环境设置」修改 `artifacts_root`）
  - 默认 HF 缓存目录：`~/.cache/huggingface/hub`（支持额外添加扫描目录）
  - 升级新版本时直接将新 `.app` 覆盖到 `/Applications/` 即可，上述目录不会被删除或重置。

---

## Windows 兼容支持（`windows/amd64`）

### 1. 交叉编译与 NSIS 安装包打包

安装包**不内置**数 GB 的 PyTorch wheel，仅随包释放 `TuneDesk.exe`、`resources\bin\uv.exe`、`THIRD_PARTY_NOTICES.md` 与 `README.md`；PyTorch 运行时在用户首次打开应用后由 `uv.exe` 按探测到的 GPU 档位按需安装。

1. **仅验证 Windows 交叉编译（无需 `uv.exe`）**

   ```bash
   CGO_ENABLED=0 wails build -platform windows/amd64
   # 产物：build/bin/TuneDesk.exe
   ```

2. **准备官方 Windows `uv.exe` 二进制文件**

   打包脚本不会自动联网下载。请从 Astral GitHub Releases（`https://github.com/astral-sh/uv/releases`）下载 **`uv-x86_64-pc-windows-msvc.zip`**，解压出 `uv.exe` 并放到 `packaging-bin/windows/uv.exe`：

   ```bash
   mkdir -p packaging-bin/windows
   unzip -o /path/to/uv-x86_64-pc-windows-msvc.zip uv.exe -d packaging-bin/windows
   ```

   也可通过 `UV_WIN_BIN` 环境变量指定本地已有的 `uv.exe` 路径。

3. **执行 NSIS 打包脚本**

   确保已安装 `makensis`（macOS：`brew install makensis`）后运行：

   ```bash
   ./scripts/package-windows.sh
   # 或自定义 uv.exe 路径
   UV_WIN_BIN=/path/to/uv.exe ./scripts/package-windows.sh
   ```

   脚本会调用 `CGO_ENABLED=0 wails build -platform windows/amd64 -webview2 download -nsis -clean`，读取 `build/windows/installer/project.nsi` 将 `uv.exe` 释放至 `$INSTDIR\resources\bin\uv.exe`、将文档释放至 `$INSTDIR\`，最终产出 `build/bin/mlx-workbench-amd64-installer.exe`。

   > **首次安装联网提示**：`-webview2 download` 仅将轻量级 WebView2 Evergreen 引导程序打入安装包；Windows 10 目标机若尚未安装 WebView2 运行时，首次运行安装器时需要保持联网以下载运行时组件。

### 2. N / I / A / DirectML / CPU 能力矩阵

与 `internal/env/gpu.go` 及 `internal/env/torch_install.go` 实现保持一致：

| Provider | 适用环境 | LoRA | DoRA | QLoRA | BF16 | FP16 | 推荐参数规模 | 预计安装体积 / 预检磁盘 | `torch` 安装源策略 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `cuda` | NVIDIA 独显 | ✅ | ✅ | ✅（`bitsandbytes`） | ✅ | ✅ | 视显存而定 | 约 3–4.5 GB / 6 GiB | 按驱动自动选 `cu124` / `cu126` / `cu128` |
| `xpu` | Intel Arc / Core Ultra | ✅ | ❌ | 实验开关 | ✅ | ✅ | 视显存而定 | 约 2.5–3.5 GB / 5 GiB | `https://download.pytorch.org/whl/xpu` |
| `rocm` | Win11 且命中 AMD 官方白名单（RX 7000/9000、Ryzen AI 等） | ✅ | ❌ | 实验开关 | ✅ | ✅ | 视显存而定 | 约 4–6 GB / 8 GiB | `https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`（可覆写） |
| `directml` | AMD RX 6000 系 / Win10 等未命中白名单 A 卡兜底 | ✅ | ❌ | ❌ | ❌ | ✅（遇算子不支持自动回退 FP32） | 0.5B–3B | 约 1–1.8 GB / 3 GiB | `torch-directml`（未覆写时跟随用户 PyPI 镜像，默认走清华源） |
| `cpu` | 无独显或手动回退 | ✅ | ❌ | ❌ | ❌ | ❌ | ≤ 1.5B | 约 0.6–1.2 GB / 2 GiB | `https://download.pytorch.org/whl/cpu` |

> **防覆盖保护**：Windows 下 `torch-venv` 采用两步安装——CUDA/XPU/ROCm/CPU 先从专用源安装 `torch`（`directml` 未覆写时跟随用户 PyPI 镜像安装 `torch-directml`）并写入 `torch_constraints.txt`，再按用户的 PyPI 镜像设置安装 `transformers`、`peft`、`trl` 等 HF 生态包，避免清华源将 GPU 版 `torch` 覆盖为 CPU 版。切换显卡 Provider 时会通过 `provider_state.json` 提示重装/重建。

### 3. Windows 10 + AMD Radeon RX 6750 GRE 12GB（`gfx1031`）说明与预期

- **后端路由**：`gfx1031`（RDNA2）不在 AMD 官方 Windows ROCm 支持列表内，且 Windows 10 不满足 Win11 ROCm 条件。应用会保守地自动推荐 **`directml`** 轻量兜底并展示风险提示。
- **训练预期**：推荐先用标准 Hugging Face `safetensors` 小模型（如 `Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-1.5B-Instruct`）跑 0.5B–3B LoRA；不支持 QLoRA / DoRA / BF16，遇到 FP16 算子不兼容时会自动回退 FP32。若需高速训练 7B 及以上模型或完整 QLoRA，建议使用 Ubuntu 双系统原生 ROCm 或 NVIDIA CUDA 环境。
- **推理聊天推荐**：强烈建议安装带 **Vulkan** 后端的 **`llama-server.exe`**（`llama.cpp` Windows Vulkan 构建）加载 GGUF 模型进行本地聊天，在 RX 6750 GRE 12GB 上体验流畅；GGUF 模式必须使用 `llama-server.exe`（未安装时直接报错提示配置 `llama.cpp`，**不会**回退至 `torch_server_helper.py`），且不支持直接挂载 PEFT LoRA（需先融合再导出 GGUF）。仅在选择 Hugging Face **目录模型**（包括动态挂载未融合 PEFT LoRA 测效）时使用内置 `torch_server_helper.py`。
- **真机验收清单**：
  1. 运行 `mlx-workbench-amd64-installer.exe`，确认 Win10 WebView2 引导与窗口渲染正常；
  2. 确认 `%LOCALAPPDATA%\MLXWorkbench\` 目录创建成功，GPU 探测识别出 RX 6750 GRE 12GB 并默认推荐 `directml`；
  3. 通过内置 `uv.exe` 安装 `torch-directml` 与 `kb-venv`；
  4. 下载 `Qwen/Qwen2.5-0.5B-Instruct`，验证轻量 LoRA 训练、Loss 曲线实时刷新与停止任务无孤儿进程残留；
  5. 验证合并导出 HF → 转换 GGUF → 托管 `llama-server.exe`（Vulkan）流式聊天（缺 `llama-server.exe` 时应明确报错不回退），以及选择 Hugging Face 目录模型（含动态挂载未融合 PEFT LoRA）时通过 `torch_server_helper.py` 流式聊天。

### 4. Windows 下 `llama.cpp` 与 GGUF 导出

- 官方 `llama.cpp` Windows Release / WinGet 包通常只含二进制与 DLL（`llama-quantize.exe`、`llama-server.exe`），推荐下载 **Vulkan** 构建版本（兼容 AMD / Intel / NVIDIA 显卡）。
- 应用按以下顺序自动探测：`自定义目录 → %LOCALAPPDATA%\MLXWorkbench\runtime\gguf-tools\ → PATH → WinGet（Links/Packages）/ LocalAppData / Program Files`。
- 导出 GGUF 时默认**复用 `torch-venv`**（无需再装一份数 GB 的 PyTorch）：在应用内点击补齐 GGUF 转换依赖时，会向 `torch-venv` 安装锁定版本 `gguf==0.19.0`（含 `sentencepiece`、`protobuf`、`numpy`，带 `torch_constraints.txt` 保护），并自动从固定标签 `gguf-v0.19.0` 下载 `convert_hf_to_gguf.py` 到 `runtime\gguf-tools\`。

### 5. Windows 数据目录与升级保护

- 固定元目录：`%LOCALAPPDATA%\MLXWorkbench\`（不放入漫游 `%APPDATA%`）
  - `app.db`、`settings.json`、`scripts\`、`artifacts\`
  - `runtime\torch-venv\`、`runtime\gguf-tools\`、`runtime\kb-venv\`、`runtime\kb-models\`
- 默认 HF 缓存：`%USERPROFILE%\.cache\huggingface\hub`（尊重 `HF_HOME`）
- Hugging Face Token 存储于 **Windows 凭据管理器**（异常时回退 `0600` 本地文件），不以明文写入 `settings.json`。
- 覆盖升级或卸载程序目录时，`%LOCALAPPDATA%\MLXWorkbench\` 内的数据库、环境、模型与产物均会完整保留。

---

## 许可证与第三方声明

本项目源码基于 [MIT License](./LICENSE) 开源。项目使用的第三方开源组件与许可证详情请参阅 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。
