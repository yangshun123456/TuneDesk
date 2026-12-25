# MLX 工作台（MLX Workbench）

面向 **Apple Silicon（`darwin/arm64`）** 的桌面级 `mlx-lm` 微调工作台，基于 **Wails v2 + Go + Vue 3** 构建，开箱支持国内镜像与独立 Python 环境隔离，覆盖从模型下载、数据准备、LoRA / QLoRA / DoRA 微调到 GGUF 导出与本地 OpenAI 兼容服务测试的完整流程。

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
- **打包 `.dmg` 额外要求**：
  - macOS 自带的 `hdiutil`
  - 提前准备好的 `darwin/arm64` 架构 `uv` 二进制文件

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

# 5. 仅构建 macOS arm64 .app（Wails 实际产出 build/bin/mlx-workbench.app，可执行文件为 Contents/MacOS/MLX 工作台）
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
   - `wails build -platform darwin/arm64 -clean`（产物为 `build/bin/mlx-workbench.app`，内部可执行文件为 `Contents/MacOS/MLX 工作台`）
   - 复制 `uv` 到 `build/bin/mlx-workbench.app/Contents/Resources/bin/uv` 并 `chmod +x`
   - 复制 `THIRD_PARTY_NOTICES.md` 到 `.app/Contents/Resources/` 与 DMG 根目录
   - 在暂存目录中将 `.app` 命名为 `MLX 工作台.app`，并附带 `/Applications` 快捷链接、`THIRD_PARTY_NOTICES.md` 与 `README.md`，生成压缩镜像 `build/bin/MLX-Workbench-arm64.dmg`

3. **可选：Developer ID 代码签名**

   未设置 `CODESIGN_IDENTITY` 时，脚本会在注入 `uv` 与 `THIRD_PARTY_NOTICES.md` 后自动执行本地 ad-hoc 重签（`codesign --force --sign -`）并校验完整性，但仍属于未公证包。若已配置苹果开发者证书，可通过 `CODESIGN_IDENTITY` 开启正式签名钩子（会先签内置 `uv`，再签 `.app`）：

   ```bash
   CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" ./scripts/package-dmg.sh
   ```

---

## 未公证 macOS 应用首次打开指引

如果安装的是未经过 Apple Developer ID 签名与公证的 `.dmg` 包，macOS Gatekeeper 会在首次启动时提示“无法验证开发者”或“已损坏”。将 **MLX 工作台.app** 拖入「应用程序（`/Applications`）」后，按以下任一方式打开：

- **方式一（界面操作）**：
  1. 在「访达」中打开 `/Applications`，对 **MLX 工作台.app** 按住 `Control` 点击（或右键）→ 选择「打开」。
  2. 在确认弹窗中再次点击「打开」。
  3. 若 macOS 仍拦截，请前往「系统设置 → 隐私与安全性」，在页面下方找到拦截提示并点击「仍要打开」。
- **方式二（终端移除隔离属性）**：
  ```bash
  xattr -dr com.apple.quarantine "/Applications/MLX 工作台.app"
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

## 许可证与第三方声明

项目使用的开源组件与许可证详情请参阅 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。
