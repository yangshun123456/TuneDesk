# TuneDesk 搜索下载体积筛选与多模态本地推理（ASR / TTS / VLM 识图）设计文档

**日期**：2026-12-25  
**状态**：待最终确认（已通过独立审阅并收敛 9 项设计边界）  
**方案**：方案 A（分阶段稳妥落地、独立 venv 隔离、轻量跨平台引擎）

---

## 1. 背景与目标

用户确认要一次性补齐搜索栏的「下载体积筛选」，并新增三大本地多模态推理能力（**不包含微调训练**）：

1. **搜索栏双维度大小筛选**：在已有的「类别（42 个 HF `pipeline_tag`）」和「参数量」筛选基础上，再补上「估算下载体积」下拉框（`< 2 GB`、`2 ~ 6 GB`、`6 ~ 12 GB`、`> 12 GB`），支持组合筛选。
2. **ASR（语音转文字）**：独立 `asr-venv` + `python/asr_helper.py`，上传本地音频文件转写为带时间戳文本，支持导出 TXT / SRT。
3. **TTS（文字转语音）**：独立 `tts-venv` + `python/tts_helper.py`，输入中文/英文文本并选择音色和语速，生成 `.wav` 在界面内试听并支持另存为。
4. **VLM 识图（视觉对话）**：复用现有「API 与聊天」页面，支持上传本地图片（base64 `image_url`）并流式多轮问答；macOS 走独立 `vlm-venv`（`mlx-vlm`），Windows 复用 `torch-venv`（`transformers`）。

**为什么这样做**：复用项目现有的「Go 控制面 + SQLite + Wails v2 + 独立 `uv` 虚拟环境 + 单行 JSON stdout 辅助脚本」模式（对标现有 `kb-venv` / `kb_helper.py`），最大限度隔离依赖冲突、不破坏现有文本微调/聊天能力。

---

## 2. 非目标与反目标

### 非目标（本期不做）
- 不做 ASR / TTS / VLM 的 LoRA 微调或训练流程。
- 不做生图（`text-to-image` / SDXL / Flux）。
- 不做 TTS 零样本参考音频克隆（如 `CosyVoice2` / `F5-TTS`，留作后续迭代）。
- 不做 macOS / Windows 实时麦克风直录（`build/darwin/Info.plist` 当前未配置 `NSMicrophoneUsageDescription`，本期以音频文件上传为主）。

### 反目标（严禁出现）
- **严禁污染** `mlx-venv` 与 `torch-venv`：ASR、TTS 和 macOS VLM 必须各自隔离在 `asr-venv`、`tts-venv`、`vlm-venv`。
- **严禁破坏现有文本聊天、RAG、模型下载与训练**：未传新字段时保持原有兼容语义，既有数据库表只通过新增迁移脚本扩展。
- **严禁回显或泄露 `HF_TOKEN`**，严禁在子进程异常/退出时遗留孤儿进程。
- **严禁无校验读取/写入用户路径**，音频/图片上传必须校验扩展名与文件大小上限。

---

## 3. 硬件与环境约束

- **macOS (Apple Silicon, arm64)**：16GB 统一内存；支持 `faster-whisper`（CPU int8）、`kokoro`（`PYTORCH_ENABLE_MPS_FALLBACK=1`）、`mlx-vlm`（Metal）。
- **Windows (amd64, 含 RX 6750 GRE 12GB DirectML)**：
  - ASR 使用 `faster-whisper`（**首版仅默认 `cpu` `int8`**；`--device auto` 若尝试 `cuda` 失败自动回退 `cpu` `int8` 并输出告警，避免在 `asr-venv` 内额外捆绑数 GB 的 CUDA/cuDNN 运行时 wheel）；`faster-whisper` 内置 `av`（PyAV），无需强制安装系统 `ffmpeg`。
  - TTS 使用 `kokoro>=0.9.4` + `"misaki[zh]"` + `soundfile` + `torch`（CPU 推理稳妥，默认中文 `lang_code='z'`），**强依赖系统 `espeak-ng`**：探测不到时在界面与日志给出清晰中文安装提示（macOS `brew install espeak-ng`；Windows 下载官方 `.msi` 并加入 `PATH`）。
  - VLM 在 Windows 下复用 `torch-venv` 中的 `transformers`（`AutoProcessor` + `AutoModelForImageTextToText` / 回退 `AutoModelForVision2Seq`），自动适配 `cuda` / `xpu` / `rocm` / `directml` / `cpu`（DirectML 遇 FP16 算子不支持沿用 FP32 回退逻辑）。**严守 `trust_remote_code=False`**，仅承诺原生集成架构。
- **Python 与镜像源**：所有新增 venv 沿用 `uv` + Python `3.12` + 用户配置的 `pypi_mirror`、`python_install_mirror`、`HF_ENDPOINT`、`HF_TOKEN` 与 `HF_HUB_DISABLE_XET=1`。
- **系统依赖边界**：Windows/macOS 打包脚本继续不内置大模型权重与 PyTorch wheel，所有推理组件均由应用内 `uv` 按需安装。

---

## 4. 方案对比（Approaches）

| 维度 | 方案 A（已选定） | 方案 B（未选） |
| --- | --- | --- |
| ASR 引擎 | 跨平台统一 `faster-whisper`（音频文件上传） | 双后端（`mlx-whisper` + `faster-whisper`）+ 麦克风直录 |
| TTS 引擎 | `kokoro` + `"misaki[zh]"`（轻量中英播报，`.wav`） | `CosyVoice2` / `F5-TTS`（支持零样本声音克隆） |
| VLM 方案 | macOS `vlm-venv`（`mlx-vlm`），Win 复用 `torch-venv` | 全平台强绑单一后端或外挂 Ollama |
| 搜索筛选 | 在现有接口上补「下载体积」双下拉框 | 另建独立本地模型索引服务 |
| 取舍 | 体积小、依赖冲突少、双端最稳、可分期交付 | 首版功能满，但下载数 GB、Win DirectML 排错成本高 |

---

## 5. 分模块详细设计

按依赖最小、交付最快的顺序分为 4 个独立子任务：

### 子任务 1：模型搜索补齐「按下载体积筛选」
- **`python/hf_helper.py`**：`search` 子命令新增 `--min-bytes`、`--max-bytes`（`int`，单位字节，`0` 表示不限）；与 `--min-params`/`--max-params` 组合使用时取交集，同样扩大扫描候选窗口（`500`～`1000`）并在无 `est_size_bytes` 元数据时跳过。
- **`internal/model/service.go`**：`HFSearchOptions` 增加 `MinBytes int64`、`MaxBytes int64` 并透传参数。
- **`app.go` & Wails 绑定**：新增 `ModelSearchHFFilteredV2`（或直接在 `ModelSearchHFFiltered` 末尾补两个可选参数——为避免破坏已有签名，将 `ModelSearchHFFiltered` 改为接收结构体 `model.HFSearchOptions`，同步更新 `frontend/src/lib/wails.ts` 与 `frontend/wailsjs/`）。*（设计决策：用单一结构体参数 `HFSearchOptions` 替代继续堆叠位置参数，更易读也便于后续扩展。）*
- **`frontend/src/views/ModelsView.vue`**：搜索栏在「参数量」旁新增「下载体积」下拉框：
  - `全部体积`（`0 / 0`）
  - `< 2 GB`（`0 / 2 GiB`）
  - `2 ~ 6 GB`（`2 GiB + 1 / 6 GiB`）
  - `6 ~ 12 GB`（`6 GiB + 1 / 12 GiB`）
  - `> 12 GB`（`12 GiB + 1 / 0`）

### 子任务 2：ASR（语音转文字）
- **路径扩展**（`internal/config/paths.go`）：新增 `ASRVenvDir`（`runtime/asr-venv`）与 `ASRModelsDir`（`runtime/asr-models`）。
- **环境管理**（`internal/env/env.go` & `internal/env/uv.go`）：
  - `env.Status` 新增 `ASRVenvReady bool`、`ASRPackages string`。
  - 新增 `EnsureASRVenv(ctx, pypiMirror, onLog)`，安装 `faster-whisper`（避免和 `mlx-venv` / `torch-venv` 混装）。
  - 探测 `asr-venv` 是否可导入 `faster_whisper`（`asr_helper.py probe`）。
- **`python/asr_helper.py`**（纳入 `python/embed.go`）：
  - 子命令 `probe`：输出 `{"event":"probe","faster_whisper":true}`。
  - 子命令 `transcribe --audio <path> --model <tiny|base|small|medium|large-v3-turbo> --language <auto|zh|en|ja> --device <auto|cpu|cuda> --cache-dir <dir>`：
    - 校验文件存在、大小上限 `500 MiB`；支持 `wav`/`mp3`/`m4a`/`flac`/`ogg`/`webm`；
    - Windows 首版 UI 默认 `cpu`（`int8`）；传 `auto` 且 CUDA 动态库缺失时自动回退 `cpu` `int8` 并输出 `warning` 事件；
    - 模型权重采用**首次转写按需下载**至 `paths.ASRModelsDir`（通过进度事件提示，首版不做独立预下载与模型管理页）；
    - 流式输出 `{"event":"progress","message":"..."}` 与 `{"event":"segment","start":0.0,"end":2.4,"text":"..."}`，完成后输出 `{"event":"done","language":"zh","duration":12.3,"text":"...","segments":[...]}`。
    - 出错输出 `{"event":"error","message":"中文可读错误"}`。
  - 环境变量注入 `HF_ENDPOINT`、`HF_TOKEN`、`HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1`。
- **Go 服务层**（`internal/media/asr.go`）：
  - *（设计决策）* ASR 作为**轻任务**运行（允许与本地 API 服务并行，不触发 `MutexModal`），并发上限为 **1 个活跃 ASR 任务**；取消句柄（`context.CancelFunc`）由 `internal/media.Service` 内部管理（对标 `internal/model` 的 `dlCancels`），并在 `app.go` 的 `shutdown` / `beforeClose` 中显式停止清理，避免侵入式重构 `internal/task/manager.go`。
  - 提供 `Transcribe(ctx, req, onEvent)`、`StopASR()`、`FormatSRT(segments)` 导出工具。
  - 新增 `app.go` 绑定：`EnvInstallASR(pypiMirror)`、`ASRTranscribe(req)`、`ASRStop()`、`DialogPickAudioFile()`。
- **前端**（新增侧边栏 `语音工具` 路由 `'voice'` → `frontend/src/views/VoiceView.vue` 的「语音转文字」Tab + `SettingsView.vue` 独立卡片）：
  - 未安装 `asr-venv` 时展示一键安装引导；
  - 选择音频文件、Whisper 模型规格（默认 `small`，附带体积与速度提示）、语言（默认 `auto`）；
  - 实时展示带时间戳分段结果、复制纯文本、导出 `.txt` / `.srt`（通过现有 `SaveFile`）。

### 子任务 3：TTS（文字转语音）
- **路径扩展**（`internal/config/paths.go`）：新增 `TTSVenvDir`（`runtime/tts-venv`）、`TTSModelsDir`（`runtime/tts-models`，通过 `HF_HOME` / `HF_HUB_CACHE` 定向缓存权重，首版按需下载）与 `TTSOutputsDir`（`artifacts/tts`）。
- **环境管理**（`internal/env/env.go` & `internal/env/uv.go`）：
  - `env.Status` 新增 `TTSVenvReady bool`、`TTSPackages string`、`EspeakFound bool`、`EspeakPath string`。
  - 新增 `EnsureTTSVenv(ctx, pypiMirror, onLog)`：安装 `kokoro>=0.9.4`、`soundfile`、`torch`、`misaki[zh]`（Windows 需提示先装 `espeak-ng`）。
  - 系统探测 `espeak-ng`（macOS 查 `PATH` + `/opt/homebrew/bin` + `/usr/local/bin`；Windows 查 `PATH` + `ProgramFiles\eSpeak NG`）。
- **Python 辅助脚本**（`python/tts_helper.py`）：
  - 子命令 `probe`：检查 `kokoro`、`soundfile` 与 `espeak-ng` 可用性。
  - 子命令 `synthesize --text <text> --voice <voice_id> --lang <z|a|b> --speed <0.7..1.5> --output <wav_path>`：
    - *（设计决策）* 首版仅支持 `z`（中文）/ `a`（美式英语）/ `b`（英式英语），不安装 `misaki[ja]`，移除日语 `j` 选项；
    - macOS 设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`；
    - 校验文本非空且长度上限 `5000` 字符，输出 24kHz 单声道 `.wav`；
    - 完成后输出 `{"event":"done","path":"<wav_path>","duration":4.2,"sample_rate":24000}`。
  - *（设计决策：先用 Kokoro 内置中英文音色列表，如中文女声 `zf_xiaoxiao`、`zf_xiaobei`、中文男声 `zm_yunjian`、`zm_yunxi`，英文 `af_heart`、`am_adam`；具体可用音色在实施时按 `kokoro>=0.9.4` 实测清单固化。）*
- **Go 服务层**（`internal/media/tts.go`）：
  - *（设计决策）* 与 ASR 一致，作为**轻任务**运行、最多 **1 个活跃 TTS 任务**，取消句柄由 `internal/media.Service` 管理并接入 `app.go` 退出清理；
  - 提供 `Synthesize(ctx, req)`，生成唯一 `.wav` 落盘到安全目录后读取并返回 base64 `data:audio/wav;base64,...` + 时长 + 输出路径（方便 `<audio>` 立即试听且无需额外起 HTTP 端口）；
  - 提供 `SaveWAVCopy(srcPath, destPath)`（校验 `srcPath` 必须位于应用 TTS 输出目录内，防任意文件读取/复制）；
  - 新增 `app.go` 绑定：`EnvInstallTTS(pypiMirror)`、`TTSSynthesize(req)`、`TTSStop()`、`TTSSaveAudio(srcPath, destPath)`。
- **前端**（`VoiceView.vue` 的「文字转语音」Tab + `SettingsView.vue` 独立卡片）：
  - 显示 `espeak-ng` 检测状态与安装指引（未装时明确拦截并提示）；
  - 文本输入框、语言/音色下拉、语速滑块（`0.7`～`1.5`）、生成按钮、内置 `<audio controls>` 试听与「保存 WAV」。

### 子任务 4：VLM 识图（复用「API 与聊天」）
- **路径与环境扩展**：
  - `internal/config/paths.go` 新增 `VLMVenvDir`（`runtime/vlm-venv`，仅 macOS 使用）。
  - `internal/env/env.go` 新增 `VLMVenvReady bool`、`VLMVersion string`、`EnsureVLMVenv(ctx, pypiMirror, onLog)`（仅 macOS 安装 `mlx-vlm`、`pillow`、`transformers`）；Windows 复用现有 `torch-venv`，探测 `pillow` 是否已安装（`PillowReady bool`），缺失时提供应用内一键补装按钮 `EnvInstallTorchPillow(pypiMirror)`（携带 `-c torch_constraints.txt` 防止覆盖 GPU 版 `torch`，不强改既有 `torchHFCorePackages` 清单）。
- **模型类型识别**（`internal/server/vlm.go`）：
  - *（设计决策）* **仅基于本地模型的 `config.json`**（检查 `architectures` / `model_type` 是否匹配原生支持的视觉语言架构：`qwen2_vl`、`qwen2_5_vl`、`qwen3_vl`、`llava`、`paligemma`、`gemma3`、`pixtral` 等）自动判定是否为 VLM，不修改 `models` 表结构。
  - **严守 `trust_remote_code=False`**（移除需要 `trust_remote_code=True` 的早期仓库承诺）。
  - 启动服务时若判定为 VLM：
    - macOS：启动 `vlm-venv` + `python/vlm_server_helper.py`；
    - Windows：启动 `torch-venv` + `python/torch_server_helper.py`（自动按 VLM 分支加载）。
    - 纯 LLM 仍保持 `mlx_lm.server` / 原有 `torch_server_helper.py` 逻辑零改动。
- **多轮历史图片与切回纯文本模型策略**（待用户确认，暂定默认）：
  - 追问时最多携带**最近 1 轮（上限 2 张）**历史图片（以及本轮新上传图片），避免请求体与临时文件暴涨；
  - 若用户在含图会话中切回纯文本 LLM 并继续发送纯文本追问：**静默剥离历史图片**继续对话，并在 UI 给轻提示；若用户本轮新附带图片则拦截提示切换 VLM 模型。
- **Python 推理脚本**：
  - **`python/vlm_server_helper.py`**（macOS）：暴露 `/health`、`/v1/models`、`/v1/chat/completions`（支持 OpenAI `content: [{type:"text"}, {type:"image_url"}]` 的 `data:image/...;base64,...` 解析到临时文件并清理，支持 SSE `stream: true`）。
  - **`python/torch_server_helper.py`**（Windows 扩展）：
    - `validate_chat_messages` 允许 `content` 为字符串或标准多模态内容数组；
    - 新增 VLM 模型检测与加载分支（`AutoProcessor` + `AutoModelForImageTextToText` / 回退 `AutoModelForVision2Seq`，保持 `trust_remote_code=False`），保留 DirectML FP16 → FP32 回退；
    - `prepare_inputs` 解码 base64 图片为 `PIL.Image`（RGB），使用 `processor.apply_chat_template` + `processor(text=..., images=..., return_tensors="pt")` 构造输入。
- **数据库迁移**（`internal/db/migrations/003_multimodal.sql`）：
  - 仅给 `chat_messages` 增加可空列 `attachments_json TEXT`（记录图片 UUID 文件名、MIME 与字节数，不存原始 base64；文件存入 `app_support/artifacts/chat-images/`，删除会话时安全清理对应文件）。
- **Go 绑定与前端**（`ApiChatView.vue`）：
  - 新增 `DialogPickImageFiles()`（筛选 `png;jpg;jpeg;webp`，单张上限 `10 MiB`，单条最多 `4` 张）与 `ChatSendStream` 的 `ImagePaths []string` 字段（Go 端校验后缀/魔数/大小后存入 `chat-images/`，仅在当次推理内存转为 base64 `image_url`）。
  - 新增 `ChatReadImageDataURL(fileName string) (string, error)` RPC（严格校验仅文件名无路径穿越且位于 `chat-images/` 目录内，避免改动 `main.go` `AssetServer`），前端按需懒加载历史消息缩略图（支持点击弹窗看大图）。
  - 聊天输入框旁增加「上传图片」按钮 + 已选图片缩略图预览与移除按钮；非 VLM 服务时若附带图片则友好提示切换多模态模型。

---

## 6. 需要开发者/构建者注意的细节（留给实现阶段）

- `internal/env/env.go` 探测 `asr-venv` / `tts-venv` / `vlm-venv` 与 `espeak-ng` 时均需加超时（沿用 `probeTimeout = 15s`），不得阻塞应用启动。
- `python/embed.go` 使用 `//go:embed *.py` 自动打包新增脚本（实施时复核匹配模式）。
- 语音工具与 VLM 推理进程统一接入 `task.Manager` 的 `Stop` / `shutdown` 清理，确保退出应用不留孤儿进程。
- `kokoro>=0.9.4` 的 `misaki[zh]` 依赖包名必须作为独立 argv 元素传给 `uv pip install`（不要经由 shell 拼接，避免 `zsh` / PowerShell 展开方括号）。
- 所有 Go/Python 错误文案沿用简体中文双层提示（`errorsx.AppError`）；新增页面视觉风格复用 `app.css` 既有变量与组件（`panel`、`badge`、`empty-state`、`LogPanel`、`ErrorCard`）。

---

## 7. 验证策略

- **单元测试（TDD）**：
  - 搜索：`hf_helper.py` 桩测试覆盖 `--min-bytes`/`--max-bytes` 单独与组合参数量筛选；Go `internal/model/service_test.go` 覆盖参数透传。
  - ASR / TTS：`internal/media` 覆盖 SRT 格式化、路径校验（拒绝越界 `SaveWAVCopy`）、参数校验、进程超时/取消与 JSON 行解析；`python` 桩测试覆盖 `asr_helper.py` 与 `tts_helper.py` 事件协议与错误分支。
  - VLM：`internal/server` 覆盖 VLM 模型识别、base64 `image_url` 构造、非 VLM 拦截与 `003_multimodal.sql` 迁移；`python/test_torch_helpers.py` 覆盖 `torch_server_helper.py` 多模态数组校验与 `vlm_server_helper.py` 报文解析。
  - Env：`internal/env` 覆盖 `BuildASRVenvCmds`、`BuildTTSVenvCmds`、`BuildVLMVenvCmds`、`espeak-ng` 探测。
- **前端校验**：`npm --prefix frontend run type-check && npm --prefix frontend run build` 通过。
- **回归测试**：`go test -timeout 60s ./...` 通过（既有 `windows_server_test.go` 竞态若复现如实标注）。
