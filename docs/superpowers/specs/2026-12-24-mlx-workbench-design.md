# MLX 工作台（`mlx-workbench`）设计文档

- **日期**：2026-12-24
- **状态**：待用户最终确认（已完成独立评审检查与修订）
- **交付形态**：macOS 原生桌面客户端（`.app` / `.dmg`，`darwin/arm64`）
- **技术栈**：Wails v2 + Vue 3 + TypeScript + Go + Python（`uv` 托管独立 `.venv` 调用 `mlx-lm`）
- **视觉风格**：A · macOS 原生雾白（浅灰侧栏 + 纯白画布 + 钴蓝主色 + 翡翠绿运行态）

---

## 1. 意图与背景

目前开源社区的 `mlx-lm` 图形界面工具在「中文友好 + 国内镜像源开箱即用 + 完整微调/导出 GGUF/API/聊天闭环 + 面向非命令行用户防呆 + 宽松分发协议」上存在明显空缺（如 M-Courtyard 采用 AGPL-3.0，MLX Studio 偏推理无微调，MLX-LoRA-Studio 偏纯训练且英文为主）。

本项目从零构建一款**全简体中文、免终端操作、适合自用也适合打包分发给其他 Apple Silicon Mac 用户**的本地大模型工作台，打通：

> **环境自检 → 模型下载与管理 → JSONL 数据校验与切分 → LoRA/QLoRA/DoRA 微调 → LoRA 管理与对比 → 融合 / GGUF 导出 → OpenAI API 服务与流式聊天 → 修正回复回流再训练**

---

## 2. 目标、非目标与反目标

### 目标（v1）
1. **零终端上手**：普通 Apple Silicon Mac 用户打开 `.app` 后，通过首次启动向导完成硬件检测、`uv` 与 `mlx-lm` 独立环境安装及镜像源选择。
2. **国内网络友好**：内置 `huggingface.co` / `hf-mirror.com` 一键切换、PyPI 国内镜像源（如清华源）可选、HF Token 配置与清晰的网络报错引导。
3. **完整训练到部署闭环**：支持模型下载/转换、JSONL 校验与自动切分、LoRA/QLoRA/DoRA 微调、Loss 曲线监控、断点续训、LoRA 产物管理与同屏对比、融合 MLX 模型、兼容全架构的 GGUF 导出与量化、本地 OpenAI 兼容 API 服务、内置流式聊天。
4. **面向统一内存的安全保护**：依据本机物理内存动态给出安全参数建议，并对重内存任务（训练 / 融合 / 转换 / 导出 / 推理服务）执行全局互斥保护，避免整机卡死或 OOM。
5. **可安心打包分发**：自研代码不依赖 AGPL 开源项目，底层基于 MIT 协议的 `mlx-lm` 与 Wails，所有业务数据与运行环境独立存放，升级 `.app` 不丢失用户数据。

### 非目标（v1 不做，留待 v1.1+）
- 不支持 Intel Mac、Windows 或 Linux。
- 不支持云端/多机分布式训练。
- 不支持 Full Fine-tuning、DPO、GRPO、PPO 等高阶训练范式（v1 聚焦 SFT 下的 LoRA / QLoRA / DoRA）。
- 不支持 PDF / DOCX / 网页自动切片生成数据集（v1 聚焦 JSONL 导入校验 + 聊天修正回流）。
- 不支持多模态（VLM）推理/训练及文生图。
- 不在 `.dmg` 首包中内置编译 `llama.cpp` 二进制（改为按需检测、一键引导安装或用户指定目录）。
- v1 不实现全套深色模式 UI（仅通过 CSS 变量预留扩展点）。
- 不做 Apple 开发者公证自动化 CI（v1 提供本地打包 `.app`/`.dmg` 脚本，留出 `codesign`/`notarytool` 接入位）。

### 反目标（出现即视为失败）
- 污染用户系统全局 Python、Homebrew Python 或 Conda 环境。
- 允许训练与 API 服务/模型导出同时运行，导致 16 GB 等中小内存 Mac 崩溃或严重卡顿。
- 直接把未翻译的 Python traceback 甩给普通用户而不说明原因与解决办法。
- 在 GGUF 导出失败或磁盘不足时静默残留数十 GB 的临时 FP16 中间文件。

---

## 3. 关键环境与技术约束

### 已确认的开发环境（本机）
- 硬件：`Apple M1 Pro`，`16 GB` 统一内存，`arm64`
- 已安装：`go1.27.4 darwin/arm64`、`node v23.11.1`、`pnpm 10.12.1`、`wails v2.17.1`（`/Users/yangshun/go/bin/wails`）、`python3`、`uv`
- 未安装：`mlx-lm`、`llama-quantize`（刚好用于验证客户端「缺失依赖引导安装」流程）

### `mlx-lm` 与生态硬约束
1. **MLX 训练与推理只能运行在 Python `mlx-lm` 上**：Go 不能替代 Python 计算引擎，只能作为桌面壳与本地控制面，通过独立 `.venv` 调度 Python 子进程。
2. **数据目录约定**：`mlx_lm.lora --data <dir>` 要求目录内存在 `train.jsonl` 与 `valid.jsonl`（可选 `test.jsonl`），每行遵循 `messages`、`text` 或 `prompt`/`completion` 格式。
3. **GGUF 导出限制**：
   - `mlx_lm.fuse --export-gguf` 原生主要支持 **Llama / Mistral / Mixtral** 等少数架构，且仅输出 **F16**。
   - 若底座为 4-bit/8-bit 量化 MLX 模型，导出前必须加 `--dequantize` 展开为 FP16，磁盘占用和峰值内存显著升高。
   - **Qwen、Gemma、Phi、DeepSeek** 等非原生支持架构，以及需要 **`Q4_K_M` / `Q5_K_M` / `Q8_0`** 等量化格式时，必须走 **`mlx_lm.fuse --dequantize` → `llama.cpp/convert_hf_to_gguf.py` → `llama-quantize`** 流程。
4. **分发与 Gatekeeper**：未签名/未公证的 macOS `.app` 首次在其他用户电脑打开时会触发系统拦截提示，打包文档与 README 需附带首次打开指引（右键打开 / 移除 quarantine 属性说明）。
5. **命名**：工作名定为 **MLX 工作台（`mlx-workbench`）**，避免与开源项目 `jjang-ai/mlxstudio` 重名。

---

## 4. 方案对比与选型

| 方案 | 说明 | 权衡与结论 |
| :--- | :--- | :--- |
| **A. Wails v2 + Vue 3 + Go + Python(`uv`)（已选）** | Go 负责控制面与 Wails 原生窗口绑定，Vue 3 渲染界面，独立 `uv` `.venv` 跑 `mlx-lm` | **最适合**：体积小（远小于 Electron）、原生 macOS 文件选择与窗口体验、复用本机 `wails v2.17.1`、无 AGPL 协议包袱，适合自用和分发 `.app`/`.dmg`。 |
| **B. Go 本地 Web 服务 + Vue 3 SPA（未选）** | 浏览器访问 `localhost` 操作 | 虽开发略轻，但无原生 `.app` 双击体验，文件/目录选择依赖手动输路径，不适合分发给非命令行用户。 |
| **C. Electron + FastAPI（未选）** | 常见跨平台桌面壳 + Python 后端 | 打包体积 200MB+，同时维护 Node 与 Python 两个重运行时，内存开销也更大，不利于 16 GB 统一内存设备。 |

**用户已决定**：选择 **方案 A**、视觉风格 **A · macOS 原生雾白**、面向 **自用 + 分发给其他 Mac 用户**。

---

## 5. 视觉与交互设计规范（A · macOS 原生雾白）

- **色彩 Token（统一走 CSS 变量，预留深色模式扩展位）**：
  - 侧边栏背景 `--bg-sidebar: #f0f2f6`
  - 主画布背景 `--bg-canvas: #ffffff`
  - 顶栏背景 `--bg-topbar: #fbfcfd`
  - 卡片/面板表层 `--bg-surface: #f6f8fb`
  - 分割线/边框 `--border-default: #e1e5ec`
  - 主文字 `--text-primary: #1c232d` / 次文字 `--text-secondary: #626d7d`
  - 主强调色（钴蓝）`--accent: #0a66d6`（激活导航底色 `#e2ecfb`，激活文字 `#0a58b8`）
  - 状态色：运行/成功 `#137a47`（底 `#e6f5ed`）、警告 `#b45309`（底 `#fef3c7`）、错误 `#c0262d`（底 `#feecec`）
- **排版与圆角**：
  - 系统中文无衬线字体栈：`-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", sans-serif`
  - 数字指标统一 `font-variant-numeric: tabular-nums`；日志、路径、JSONL 与命令示例使用 `"SF Mono", ui-monospace, Menlo, monospace`。
  - 面板圆角 `8px`、控件圆角 `6px`，避免夸张渐变和重阴影。
- **窗口布局**：
  - 推荐默认窗口尺寸 `1200 × 780`（最小 `980 × 640`）。
  - 左侧固定宽导航栏（约 `216px`），顶部显示品牌名 `MLX 工作台` 与红黄绿窗口控制区协调留白（采用 `TitleBar` 协调布局或原生标题栏），底部常驻 **统一内存占用条 + 当前重任务状态/互斥提示**。
  - 侧边栏 7 个一级模块：
    1. `模型下载与库`
    2. `训练数据`
    3. `微调训练`
    4. `LoRA 管理`
    5. `导出 GGUF`
    6. `API 与聊天`
    7. `环境设置`

---

## 6. 功能模块设计

### 6.1 首次启动向导 & 环境设置
- **硬件与环境自检**：
  - 检测 CPU 架构（非 `arm64` 显示清晰阻断说明并禁止启动训练/推理）。
  - 检测统一内存总量（如 8 / 16 / 24 / 32+ GB）与可用磁盘空间，据此计算全局推荐参数档位。
  - **内置 `uv`（已确认）**：打包阶段将 `uv`（`darwin/arm64`，Apache 2.0 / MIT 双协议）直接内置到 `.app` 资源目录中，运行时优先使用内置 `uv`（或用户指定的系统 `uv`），避免首次启动被 GitHub/`astral.sh` 网络卡住，且不修改用户 `~/.zshrc` 或系统路径。
  - **Python 3.11+ 与独立主 `.venv`**：主计算环境固定放在 `~/Library/Application Support/MLXWorkbench/runtime/mlx-venv/`；若本机没有可用 arm64 Python 3.11+，通过内置 `uv python install` 拉取，并支持配置国内镜像环境变量（如 `UV_PYTHON_INSTALL_MIRROR`，在向导中可与 PyPI 清华镜像源联动切换），避免触发 macOS 旧版 `/usr/bin/python3` 或 Xcode CLT 弹窗。
  - 检测 `mlx-venv` 中的 Python 版本、`mlx`、`mlx-lm`、`huggingface_hub`、`transformers` 是否就绪及版本；支持一键安装/修复/升级，安装日志实时滚动显示。
  - 可选安装源：PyPI 默认源 / 清华镜像源。
- **网络与凭据**：
  - Hugging Face 站点切换：`https://huggingface.co` / `https://hf-mirror.com`（向导内可一键测速或手动选择，默认提供国内镜像选项）。
  - HF Token（用于受限/gated 模型）：安全保存（优先 macOS Keychain；若 Keychain 不可用则以 `0600` 权限落盘并明确提示）。
- **外部工具（`llama.cpp` + 按需转换 `.venv`，已确认）**：
  - 不将 `llama.cpp` 塞入安装包；按需检测 `llama-quantize` 与 `convert_hf_to_gguf.py` 是否可用（自动检查 `PATH`、Homebrew `libexec/` 目录及用户自定义路径）。
  - 未安装时在「环境设置」和「导出 GGUF」页提供清晰状态、可复制的 `brew install llama.cpp` 安装指引与「指定本地 `llama.cpp` 目录」入口。
  - 针对 `convert_hf_to_gguf.py` 所需的 Python 依赖（`gguf`、`torch`、`sentencepiece` 等，约 1 GB+），提供**按需一键创建独立转换环境 `runtime/gguf-venv/`**（支持国内 PyPI 镜像，优先按目标 `llama.cpp` 自带 requirements 或精简依赖清单安装），与主 `mlx-venv` 完全隔离。
- **存储与诊断（默认工程决策）**：
  - 核心运行态数据（SQLite `app.db`、`settings.json`、`scripts/`、`runtime/mlx-venv/`、`runtime/gguf-venv/`）**固定**在 `~/Library/Application Support/MLXWorkbench/` 下，不允许迁移（避免破坏 Python `.venv` 内写死的绝对路径）。
  - 用户可在设置中修改**大体积产物目录**（存放新创建的 `datasets/`、`runs/`、`adapters/`、`exports/`）以及**模型缓存目录**（默认 `~/.cache/huggingface/hub`）；修改后**仅对新下载/新创建项生效**，不强制搬迁已有文件，SQLite 中已有记录继续保留原绝对路径，模型库支持多根目录扫描。
  - 提供「导出诊断包（`.zip`）」：脱敏环境信息 + 最近错误日志 + 任务记录，方便用户反馈排查。

### 6.2 模型下载与库
- **推荐列表与 HF 搜索**：
  - 内置精选中文友好 `mlx-community` 4-bit 模型清单（如 Qwen2.5/Qwen3、Llama 3.2、DeepSeek-R1-Distill 等轻量与 7B/8B 档位，标注推荐内存下限）。
  - 支持按关键词搜索 Hugging Face Hub 模型（过滤/优先显示 MLX 可用仓库），显示下载量、量化位数与仓库大小估算（可用时）。
- **下载任务管理**：
  - 多任务下载队列（纯 IO 任务，可与轻量操作并行，不受 GPU 互斥锁阻断），支持进度条、速度、取消与断点续传（基于 `huggingface_hub.snapshot_download`），下载前预检磁盘空间。
- **本地模型库**：
  - 自动扫描 HF 缓存目录并合并用户手动导入的本地 MLX 模型目录（校验 `config.json`、`tokenizer`、`*.safetensors`）。
  - 展示模型名、路径、架构（`model_type`）、是否量化（4/8-bit 或 FP16）、占用体积、来源（HF/本地/融合产物）、是否支持 `mlx-lm` 原生 GGUF 导出。
  - 支持打开 Finder 目录、查看 `config.json` 摘要、安全删除（二次确认并提示是否影响已关联的 LoRA）。
- **模型转换与量化（`mlx_lm.convert`）**：
  - 支持将已下载或本地的 HF Safetensors 模型转换为 MLX 格式，可选是否量化及位数（4-bit / 8-bit），受统一内存互斥锁保护。

### 6.3 训练数据
- **导入方式**：
  - 支持拖入或通过原生文件对话框选择单个 `.jsonl` 文件，或包含 `train.jsonl`/`valid.jsonl` 的目录。
- **格式识别与校验**：
  - 自动识别 `messages`（多轮对话）、`text`（纯文本）、`prompt`/`completion`（指令补全）三种 `mlx-lm` 支持的格式。
  - 逐行校验 JSON 合法性、必填字段及类型；发现错误时精确列出「行号 + 中文原因」，支持查看原始行预览与一键导出仅含合法行的新副本。
- **数据切分与统计**：
  - 导入单文件时可配置比例（默认 `90% / 10% / 0%`）和随机种子，自动生成独立的规范目录（含 `train.jsonl`、`valid.jsonl` 及可选 `test.jsonl`），存放在应用数据目录 `datasets/<id>/`。
  - 统计样本数、字符/近似 Token 长度分布（P50/P95/Max，选择基座模型后调用其真实 tokenizer 抽样或全量计算），高亮提醒超过 `max_seq_length` 会被截断的样本比例。
- **Chat Template 渲染预览**：
  - 可选择某个本地基座模型，抽样前 5 条数据按该模型的 `tokenizer.apply_chat_template` 实时预览最终喂给模型的文本，防止模板不一致。
- **追加回流（已确认）**：
  - 「API 与聊天」中修正后的回复**只允许写入 `messages` 格式的数据集**（若当前只有 `text` / `prompt-completion` 数据集或暂无数据集，引导新建一个 `messages` 数据集）。
  - 修正样本先追加至目标数据集目录下的**待合并队列 `pending.jsonl`**，绝不原地修改已有的 `train.jsonl` / `valid.jsonl`，保证历史训练任务可复现。
  - 「训练数据」页会显示待合并条数徽标；点击「合并并生成新版本数据集」时，将该数据集现有的 `train.jsonl` + `valid.jsonl`（含可选 `test.jsonl`）与 `pending.jsonl` 汇总，按用户确认的比例与随机种子**新建不可变版本目录 `datasets/<new_id>/`**（记录 `parent_dataset_id`），并清空原数据集的 `pending.jsonl`（或标记已合并至新版本，默认清空待合并计数并记录合并去向）。

### 6.4 微调训练
- **训练配置**：
  - 选择本地基座模型 + 已就绪的数据集。
  - 训练模式：`QLoRA`（基座已量化时自动默认）、`LoRA`、`DoRA`（对应 `mlx_lm.lora --fine-tune-type`）。
  - 常用参数表单：`iters`（可按「目标轮数 epochs」自动换算建议 `iters`）、`batch_size`、`learning_rate`、`max_seq_length`、`num_layers`（LoRA 层数）、`lora_parameters`（`rank`/`scale`/`dropout`，写入 YAML config 传入 `mlx_lm.lora -c`）、`grad_checkpoint`、`mask_prompt`、`steps_per_report`、`steps_per_eval`、`save_every`、`val_batches`、`seed`。
  - 预设档位：按本机统一内存自动提供「保守省内存 / 平衡推荐 / 高质量」三档一键填充。
- **内存估算与风险提示**：
  - 启动前根据基座体积/位数 + `batch_size` + `max_seq_length` + `grad_checkpoint` 给出估算内存区间（经验公式，清晰标注为“估算值”），超过本机总内存 75% 时黄色告警、超过 90% 时建议降 `batch_size` 或开 `grad_checkpoint`。
- **执行监控与控制**：
  - 调用 `mlx_lm.lora -c <run_config.yaml>` 启动受控子进程（支持设置自定义输出目录 `runs/<run_id>/adapters/`）。
  - Go 后端逐行解析 stdout/stderr，提取 `Iter`、`Train loss`、`Val loss`、`Learning Rate`、`It/sec`、`Tokens/sec`、`Peak mem`，实时推送前端绘制 Train/Val Loss 双曲线（支持缩放/悬停查看具体步数）。
  - 保留可搜索/可折叠的原始日志面板与一键复制日志。
  - 支持优雅停止（向进程组发 `SIGINT`/`SIGTERM`，超时再 `SIGKILL`），以及 **断点续训（默认工程决策）**：鉴于 `mlx_lm.lora --resume-adapter-file` 仅恢复 LoRA 权重（不恢复优化器状态、步数和学习率调度），续训**一律创建新的 `training_run` 与独立 `adapter_dir`**，通过 `parent_run_id` / `parent_checkpoint` 关联来源，界面明确说明「基于该检查点继续训练（创建新任务，仅加载权重）」，避免覆盖旧权重或破坏曲线连续性。
  - 每轮训练完整持久化至 SQLite：配置 YAML 快照、关联模型与数据集 ID、起止时间、最终/最佳 Loss、状态（`queued` / `running` / `completed` / `stopped` / `failed`）、错误翻译信息。

### 6.5 LoRA 管理
- **产物列表与详情**：
  - 汇总所有训练产出的 Adapter（也支持手动导入外部 `adapters` 文件夹并选择关联的基座模型）。
  - 展示名称（可重命名/备注）、关联基座模型、训练模式/关键超参快照、最佳 Val Loss、创建时间、总体积及中间 checkpoint 文件列表（`0000100_adapters.safetensors` 等）。
  - 支持删除单个废弃 checkpoint 或整个 Adapter（二次确认）、在 Finder 打开目录。
- **同屏对比测试（Base vs LoRA）**：
  - 针对同一条 Prompt（及 System Prompt / 温度参数），顺序执行「基座模型」与「基座 + 选中 LoRA（及指定 checkpoint）」生成，并排展示回复、耗时、tok/s，帮助直观判断微调效果（我的默认决策：为保护 16 GB 统一内存，顺序加载对比而不是同时把两个模型驻留内存；若模型已支持热挂 adapter，则复用基座进程减少等待）。
- **融合为独立 MLX 模型（`mlx_lm.fuse`）**：
  - 选中 Adapter + checkpoint 后可融合为独立 MLX 目录（可选是否 `--dequantize`），融合完成后自动登记进「模型下载与库」列表。

### 6.6 导出 GGUF
- **流程向导化**（清晰标出实际走的导出路径）：
  - 选择「本地独立模型」或「基座模型 + 指定 LoRA/checkpoint」。
  - Go 自动读取基座 `config.json` 的 `model_type` 判定路径：
    - **原生快速路径**（`llama` / `mistral` / `mixtral` 等 `mlx-lm` 原生支持架构且目标格式为 `F16`）：直接 `mlx_lm.fuse --dequantize --export-gguf`（若原模型非量化则跳过反量化）。
    - **通用转换路径**（Qwen / Gemma / Phi / DeepSeek 等，或目标格式为 `Q8_0` / `Q5_K_M` / `Q4_K_M` / `Q4_0`）：先 `mlx_lm.fuse --dequantize` 生成临时 FP16 HF 目录 → 调用 `llama.cpp` 的 `convert_hf_to_gguf.py --outtype f16` → 若选量化等级则再调用 `llama-quantize`。
- **空间与依赖预检**：
  - 若走通用路径但未检测到 `llama.cpp`，直接在当前页展示引导卡片（一键复制 `brew install llama.cpp`、说明转换脚本位置、提供选择本地目录按钮）。
  - 若 `llama.cpp` 已就绪但独立转换环境 `runtime/gguf-venv/` 尚未创建/缺依赖（`gguf` / `torch` / `sentencepiece` 等），在当前页显示「一键安装转换依赖」按钮（走所选 PyPI 镜像，安装日志实时可见）。
  - 预估中间 FP16 目录 + F16 GGUF + 目标量化 GGUF 的峰值磁盘占用；空间不足时阻断并告知至少需要释放多少 GB。
  - 提供「导出成功后自动清理临时 FP16 与未量化中间文件」勾选项（**默认开启**）；即使失败或用户取消，也提供明确提示并自动或一键清理临时目录。
- **Ollama 衔接**：
  - 导出完成后可一键生成配套 `Modelfile`（包含合适模板与基础参数注释）；若本机检测到 `ollama`，额外提供一键「导入到 Ollama（`ollama create`）」按钮。

### 6.7 API 与聊天
- **本地 API 服务（托管 `mlx_lm.server`）**：
  - 选择「基座/融合模型」或「基座模型 + LoRA Adapter」。
  - 可配置：监听 Host（默认 `127.0.0.1`；开启「允许局域网访问」切 `0.0.0.0` 并显示安全提醒）、Port（默认 `8080`，冲突时自动检测提示）、可选 API Key（Go 层提供轻代理或在透传校验时强一致校验——见第 7 节说明）、默认 `max_tokens` / `temp` / `top_p`。
  - 展示实时状态（启动中/运行中/已停止/异常）、PID、运行时长、日志流、一键复制接口地址、`curl` 与 Python `openai` SDK 示例代码。
- **在线流式聊天**：
  - 连接当前运行中的托管 API 服务（若未启动，聊天页顶部提供「一键启动选中模型并对话」按钮）。
  - 支持 System Prompt、采样预设（精准/均衡/创意 + 高级折叠面板 `temperature` / `top_p` / `repetition_penalty` / `max_tokens`）、流式输出与中断生成。
  - 自动折叠 `<think>...</think>` 推理内容块，展示耗时、首字延迟（TTFT）与生成速度（tok/s）。
  - 会话持久化到 SQLite（新建/重命名/删除/清空、多轮上下文管理）。
  - **数据回流闭环**：每条助手回复提供「修正并加入训练集」按钮，打开弹窗编辑理想回复并选择目标 `messages` 数据集（支持快速新建），以 `messages` 格式追加写入其 `pending.jsonl` 待合并队列。

### 6.8 全局任务调度与统一内存互斥
- 统一由 Go `TaskManager` 调度以下互斥重任务：`train`、`fuse`、`export_gguf`、`convert_mlx`、`serve`、`compare_eval`。
- **互斥规则**：同一时刻最多允许 1 个重任务运行。若用户启动新重任务时已有重任务在跑：
  - 若当前在跑的是 `serve`（API 服务），弹窗提示「将暂停当前 API 服务以释放统一内存，确认继续？」，用户确认后先优雅停止 `serve` 再启动新任务；
  - 若当前在跑的是 `train` / `export_gguf` / `fuse` / `convert_mlx`，弹窗提示任务名称与进度，不允许静默抢占，用户可选择「取消」或「终止当前任务后切换」。
- **允许并行的轻任务**：模型下载（纯网络 IO）、JSONL 校验/统计/切分、环境检测、读取文件/元数据。
- 侧边栏底部实时轮询显示系统统一内存使用情况（macOS `vm_stat` / `sysctl` 或 cgo/mach 读取物理内存与已用估算）与活跃任务进度徽标。

---

## 7. 架构设计与关键技术约定

### 目录结构（仓库规划）
```text
mlx-lm客户端/
├── app.go                    # Wails 绑定入口（暴露给前端的 RPC 方法）
├── main.go                   # Wails 启动配置、窗口属性、生命周期钩子
├── wails.json                # Wails v2 构建配置
├── internal/
│   ├── config/               # 应用路径、settings.json、Keychain/Token 管理
│   ├── db/                   # SQLite（modernc.org/sqlite，纯 Go 无 CGO 依赖）迁移与 CRUD
│   ├── env/                  # 芯片/内存/磁盘检测、uv 下载托管、.venv 与 mlx-lm 管理、llama.cpp 检测
│   ├── task/                 # 全局互斥任务管理器、进程组启停、日志缓冲、事件广播
│   ├── errorsx/              # Python/HF/MLX 常见报错 -> 中文解释与修复建议映射
│   ├── model/                # HF 搜索、镜像配置、下载队列管理、缓存扫描、convert 封装
│   ├── dataset/              # JSONL 校验、schema 识别、切分、统计、回流追加
│   ├── train/                # LoRA YAML 生成、mlx_lm.lora 调度、metrics 正则解析、断点续训
│   ├── adapter/              # LoRA 元信息、checkpoint 管理、fuse 调度、Base vs LoRA 对比
│   ├── export/               # 架构判定、原生/llama.cpp GGUF 流水线、磁盘预检、清理、Modelfile
│   ├── server/               # mlx_lm.server 托管、API Key 本地校验代理、聊天流式代理/直连
│   └── sysmon/               # macOS 统一内存与磁盘占用采集
├── python/                   # 内嵌（embed）进 Go 二进制并释放到运行时目录的轻量辅助脚本
│   ├── hf_helper.py          # 镜像源/Token 搜索、snapshot_download 进度 JSON 输出
│   ├── tokenizer_helper.py   # 真实 tokenizer 长度统计与 chat_template 渲染预览
│   └── compare_helper.py     # 可选：单次对比推理输出结构化 JSON（或走本地 server）
├── frontend/                 # Vue 3 + TypeScript + Vite + Tailwind CSS（或简洁语义 CSS）
│   ├── src/
│   │   ├── styles/tokens.css # macOS 原生雾白设计变量
│   │   ├── views/            # 7 个一级页面 + Onboarding 向导
│   │   ├── components/       # Loss 曲线、日志面板、任务确认弹窗、内存条、报错折叠卡片
│   │   ├── stores/           # Pinia 状态管理（同步 Go 事件）
│   │   └── lib/wails.ts      # 封装 Wails 绑定与事件订阅
├── scripts/
│   └── package-dmg.sh        # darwin/arm64 构建 .app 并制作 .dmg
└── docs/superpowers/specs/
```

### 关键架构决策（我的默认决策，供你核对）
1. **纯 Go SQLite（`modernc.org/sqlite`）**：避免 CGO 交叉编译或 Xcode CLT 环境踩坑，构建 Wails 应用更稳。
2. **辅助 Python 脚本随二进制 `//go:embed` 释放**：确保打包 `.app` 分发给别人时不会出现“找不到脚本路径”的问题，每次启动按版本号比对同步到 `~/Library/Application Support/MLXWorkbench/scripts/`。
3. **Go 与 Python 的结构化通信**：
   - 下载进度、tokenizer 统计等辅助脚本通过 stdout 输出单行 JSON（如 `{"event":"progress", ...}`）。
   - `mlx_lm.lora` 等官方 CLI 直接跑子进程，Go 按行解析指标并通过 Wails `EventsEmit` 推送前端；所有子进程使用独立进程组（`Setpgid: true`），停止任务或关闭应用时整组清理，杜绝僵尸进程霸占 GPU 内存。
4. **API Key 保障**：若用户设置了 API Key，Go 启动轻量反向代理监听用户选择的对外端口，校验 `Authorization: Bearer <key>` 后转发至本地随机内部端口的 `mlx_lm.server`（若未设置 API Key 仍可由该代理统一记录请求状态/优雅报错，且避免外部直接访问未受保护端口）。
5. **模型比较方式**：`Base vs LoRA` 默认通过单次加载顺序推理（复用本地 `mlx_lm` 调用），避免 16 GB 设备双模型并发 OOM；界面上明确提示“正在运行第 1/2 组：基座模型…”进度。
6. **默认数据与运行时目录**：SQLite、`settings.json`、`scripts/`、`runtime/mlx-venv/`、`runtime/gguf-venv/` 固定放 `~/Library/Application Support/MLXWorkbench/`；大体积产物（`datasets/`、`runs/`、`adapters/`、`exports/`）默认在其下，但可改至其他磁盘且仅影响新创建项；模型权重默认复用 `~/.cache/huggingface/hub`（可改并支持多根目录扫描），避免重复下载大模型。
7. **内置 `uv` 打包**：`scripts/package-dmg.sh` 负责将 `darwin/arm64` 的 `uv` 二进制打入 `.app/Contents/Resources/bin/uv`（保留其 Apache 2.0 / MIT 许可声明）。
8. **Token 安全性**：HF Token 优先存 macOS Keychain（调用 `security` 命令或轻量封装），退回方案为 `0600` 权限 JSON 文件。

### 核心 SQLite 表概览
- `settings`：键值配置（镜像源、PyPI 源、存储目录、默认端口、向导完成状态等）
- `models`：本地已登记模型（含手动导入与融合产物，`id`, `repo_id`, `local_path`, `model_type`, `quant_bits`, `size_bytes`, `source`, `created_at`）
- `datasets`：数据集记录（`id`, `name`, `parent_dataset_id`, `dir_path`, `format_type`, `train_count`, `valid_count`, `test_count`, `pending_count`, `token_stats_json`, `status`, `created_at`）
- `training_runs`：训练任务记录（`id`, `name`, `parent_run_id`, `parent_checkpoint`, `base_model_id`, `dataset_id`, `adapter_dir`, `config_yaml`, `mode`, `status`, `best_val_loss`, `final_train_loss`, `started_at`, `finished_at`, `error_summary`）
- `training_metrics`：曲线采样点（`run_id`, `step`, `split`, `loss`, `lr`, `it_per_sec`, `tok_per_sec`, `peak_mem_gb`, `ts`）
- `adapters`：LoRA 资产（`id`, `name`, `run_id`, `base_model_id`, `adapter_path`, `best_checkpoint`, `notes`, `created_at`）
- `export_jobs`：导出/融合/转换任务记录（`id`, `kind`, `source_model_id`, `adapter_id`, `checkpoint`, `target_format`, `output_path`, `status`, `error_summary`, `created_at`）
- `chat_sessions` & `chat_messages`：会话元数据与消息内容（含 `role`, `content`, `reasoning`, `ttft_ms`, `tok_per_sec`, `model_label`, `created_at`）

### 统一中文报错翻译策略（`internal/errorsx`）
每条失败记录保存两层信息：
- `user_message`：面向普通用户的中文结论 + 建议操作（如「磁盘空间不足：本次导出预计需要约 29 GB 临时空间，当前仅剩 14 GB，请清理磁盘或更换输出目录」）；
- `raw_detail`：完整 stderr/traceback，界面默认折叠，点击「查看技术详情」或「导出诊断包」可展开复制。

首批必须覆盖的常见报错类别：
- 非 Apple Silicon / 芯片不支持
- `uv` 或网络下载超时（建议切换 `hf-mirror` / 清华源）
- Hugging Face 401/403 gated 模型权限错误（引导填写 HF Token 并先去网页同意协议）
- JSONL 编码/解析/字段缺失错误（附具体行号）
- Metal / Unified Memory OOM（建议降低 `batch_size` / `max_seq_length` 或开启 `grad_checkpoint`）
- `mlx_lm.fuse --export-gguf` 不支持该 `model_type`（自动切通用路径或提示安装 `llama.cpp`）
- 找不到 `llama-quantize` / `convert_hf_to_gguf.py`
- 端口被占用

---

## 8. 留给实现阶段的细节

以下决策不影响产品形态与整体架构，由实现阶段自行敲定并在计划中说明：
- Vue 3 图标库（如 `lucide-vue-next`）与 Loss 曲线库（`echarts` 或 `chart.js` / 轻量自定义 SVG）。
- 前端 UI 组件采用手写轻量原生风组件库还是 `radix-vue` / `reka-ui` 无头组件叠加设计 token。
- `hf_helper.py` 具体使用的 Hugging Face 搜索参数与分页大小。
- SQLite migration 工具（嵌入式版本号 SQL 文件即可，避免引入重型 ORM）。
- `mlx_lm.lora` 输出解析的正则兼容范围（需实测安装后的最新版 `mlx-lm` 实际输出样例并编写 Go 单元测试覆盖）。
- 推荐模型清单的具体初始条目（实现时结合当时 `mlx-community` 上最新稳定且 16 GB 可跑的中文友好仓库核对）。
- 退出应用时若仍有后台训练任务运行，采用「二次确认弹窗并清理子进程」的交互文案与超时时间。
