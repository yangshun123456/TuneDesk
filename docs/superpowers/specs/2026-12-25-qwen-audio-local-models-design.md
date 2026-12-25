# TuneDesk 本地 Qwen3-ASR / Qwen3-TTS 模型接入与多模态模型分类设计文档

**日期**：2026-12-25  
**状态**：定稿待审批（方案 A + Windows CUDA 兼容已由用户确认，已通过独立实现前审阅并合入全部 5 项修订）  
**关联前序文档**：[2026-12-25-multimodal-asr-tts-vlm-design.md](./2026-12-25-multimodal-asr-tts-vlm-design.md)

---

## 1. 背景与目标

用户希望在 TuneDesk 中直接使用自己通过「模型库 / 推荐与搜索」下载（或手动导入）的本地多模态模型，尤其是 **Qwen3-ASR**（`model_type: "qwen3_asr"`）与 **Qwen3-TTS**（`model_type: "qwen3_tts"`），同时理顺 **识图（VLM）** 与模型库的归类关系。

现状差距：
1. **ASR**：`VoiceView.vue` 与 `python/asr_helper.py` 写死了 5 个 `faster-whisper` 规格（`tiny` / `base` / `small` / `medium` / `large-v3-turbo`），转写时另行下载 CTranslate2 权重至 `runtime/asr-models`，完全不读取本地模型库。
2. **TTS**：`VoiceView.vue` 与 `python/tts_helper.py` 写死只用 Kokoro（17 个内置音色），权重另行下载至 `runtime/tts-models`，没有选择本地 TTS 模型的入口。
3. **VLM（识图）**：后端 `internal/server/vlm.go` 已经按 `config.json` 自动识别本地模型库中的 VLM 模型并切换 `mlx-vlm`（macOS）/ `torch_server_helper.py`（Windows），但 `ModelsView.vue` 第 651 行文案仍写着“当前微调与聊天仅支持语言模型”，且模型库与聊天下拉框未按能力区分 `LLM / VLM / ASR / TTS`，导致语音模型也会混入聊天模型下拉框。

**本期目标（方案 A）**：
1. 在「语音工具 → 语音转文字（ASR）」保留原有 `faster-whisper`，新增 **Qwen3-ASR（本地模型）** 引擎选项，直接选用本地模型库中已下载的 `qwen3_asr` 模型。
2. 在「语音工具 → 文字转语音（TTS）」保留原有 `Kokoro`，新增 **Qwen3-TTS（本地模型）** 引擎选项，直接选用本地模型库中已下载的 `qwen3_tts` 模型，并按 `tts_model_type` 自动适配 `custom_voice`（预设音色 + 语气指令）、`voice_design`（文字描述生成音色）与 `base`（参考音频零样本克隆）。
3. 延续项目既有的独立 `uv` 虚拟环境隔离模式，按权重格式与平台路由：
   - **macOS + MLX 格式权重（`mlx-community/*`）**：使用独立 `mlx-audio-venv`（`mlx-audio`），走 Apple Silicon Metal 加速。
   - **Windows + HF 原版权重（`Qwen/*`）**：使用独立 `qwen-audio-venv`（`qwen-asr` + `qwen-tts`，通过 `uv --override` 统一 `transformers==4.57.6`）。
   - **macOS + HF 原版权重（`Qwen/*`）**：可选安装 `qwen-audio-venv` 直接运行官方权重（MPS / CPU），避免用户必须重复下载 MLX 转换版。
4. 为 `ModelRecord` 增加动态推导的 `capability`（`llm` / `vlm` / `asr` / `tts`）与 `tts_model_type`（不改 SQLite 表结构），更新 `ModelsView.vue` 能力标签与提示文案，并在 `ApiChatView.vue` 模型下拉框中过滤掉 `asr` / `tts` 模型。

---

## 2. 非目标与反目标

### 非目标（本期不做）
- 不做 `Qwen3-ASR` / `Qwen3-TTS` 的微调训练或导出 GGUF。
- 不做实时麦克风录音（`Info.plist` 仍无麦克风权限，参考音频与待转写音频均通过文件选择器导入）。
- 不强行适配所有任意第三方 HF 语音仓库（如 CosyVoice、F5-TTS、ChatTTS、SenseVoice、Fish-Speech、MMS-TTS 等）；本期仅承诺 `qwen3_asr` 与 `qwen3_tts` 家族，外加已有 `faster-whisper` / `Kokoro` / 原生 `VLM`。
- 不在本期引入 `Qwen3-ForcedAligner` 词级强制对齐（Qwen3-ASR 先输出分段文本与引擎提供的粗粒度时间范围；若引擎未返回时间戳，前端明确标注“无时间戳”且禁用/提示导出 SRT 语义）。
- 不改变既有 `trust_remote_code=False` 的 VLM 安全策略。
- 不做 `faster-whisper` CTranslate2（`model.bin`）目录或 `Kokoro` `.pth` 目录的扫描入库（用户当前下载的是 Qwen3-ASR / Qwen3-TTS，均为 `config.json + *.safetensors`）。

### 反目标（严禁出现）
- **严禁污染** `mlx-venv`、`torch-venv`、`asr-venv`、`tts-venv`、`vlm-venv`：Qwen 语音依赖（尤其是 `qwen-asr` / `qwen-tts` 锁定的 `transformers==4.57.x`）必须隔离在 `mlx-audio-venv` 与 `qwen-audio-venv` 中。
- **严禁破坏向后兼容**：`ASRRequest.Engine` / `TTSRequest.Engine` 为空时默认走现有 `faster-whisper` / `kokoro`；不修改 SQLite `models` 表结构。
- **严禁信任前端传入的原始模型目录路径**：Go 层一律通过 `model_id` 查询 SQLite `models` 表获取 `local_path` 并校验 `model_type` / `format`，禁止前端直接指定任意 `model_dir`。
- **严禁无校验读取参考音频 / 输出文件**：TTS `base` 变体的 `ref_audio_path` 必须校验常规文件、扩展名白名单与大小上限；输出 `.wav` 导出继续复用 `SaveWAVCopy` 路径越界与符号链接防护。
- **严禁阻塞应用启动**：`env.Detect()` 对新环境的探测必须只做轻量元信息/模块存在性检查（`importlib.metadata` / `find_spec`），不得在启动探测时导入 `torch` / `mlx_audio` / `qwen_asr` / `qwen_tts`，并沿用 `probeTimeout = 15s`。
- **严禁回显或泄露 `HF_TOKEN`**，严禁在子进程异常或应用退出时遗留孤儿进程。

---

## 3. 硬件、平台与依赖约束

| 平台与权重格式 | 目标虚拟环境 | 核心依赖 | 推理设备策略 |
| --- | --- | --- | --- |
| Windows (amd64) + `hf` 格式（如 `Qwen/Qwen3-*`） | `runtime/qwen-audio-venv` | `torch` + `torchaudio`（NVIDIA GPU 存在时复用 `torch-venv` 两步法装 `cu124/cu126/cu128`，否则装 `cpu`）+ `qwen-asr` + `qwen-tts` + `av`（`--override` 锁定 `transformers==4.57.6`，`-c torch_constraints.txt` 锁住 `torch`/`torchaudio`） | 检测到 NVIDIA GPU 并已装 CUDA wheel 时默认 `auto`（优先 `cuda`，异常回退 `cpu` 并告警）；否则默认 `cpu`（DirectML 对多码本算子兼容性不稳定，首版不启用 DirectML） |
| macOS (arm64) + `mlx` 格式（如 `mlx-community/Qwen3-*`） | `runtime/mlx-audio-venv` | `mlx-audio`、`soundfile`、`av`（PyAV 预解码非 WAV 音频） | Metal / Apple Silicon 统一内存（16GB 推荐 0.6B/1.7B 4bit~8bit 或 0.6B bf16） |
| macOS (arm64) + `hf` 格式（如 `Qwen/Qwen3-*`） | `runtime/qwen-audio-venv`（可选安装） | `torch` + `torchaudio`（PyPI）+ `qwen-asr` + `qwen-tts` + `av`（`--override` 锁定 `transformers==4.57.6`） | `auto` 优先尝试 `mps`（失败自动回退 `cpu` 并告警），同时提示用户“下载 `mlx-community/*` 版本并使用 `mlx-audio-venv` 速度和内存更优” |
| Windows + `mlx` 格式 | 不支持 | — | Go 层直接拦截并返回中文引导（MLX 权重仅支持 macOS，请下载官方 `Qwen/Qwen3-*` 仓库） |

**关键依赖约束（已核实）**：
- **Windows NVIDIA CUDA 兼容（复用 `torch-venv` 两步安装模式）**：标准 PyPI / 清华源在 Windows 下仅提供 CPU 版 `torch`。因此 `qwen-audio-venv` 在 Windows 下探测到 NVIDIA GPU（复用 `DetectWindowsGPUs` / `CUDAVersion` 与 `ResolveTorchIndexURL("cuda", cudaVersion, cfg.PyTorchIndexURL)`）时，安装前先做磁盘空间预检（CUDA 模式建议 ≥ 8 GiB），随后按两步法执行：
  1. `uv pip install` 从对应 CUDA wheel 索引源安装 `torch` 与 `torchaudio`（同时安装 `torchaudio` 避免后续被 PyPI 拉取 CPU 版覆盖 CUDA ABI），并探测一次真实版本与 `torch.cuda.is_available()`，写入 `qwen-audio-venv/torch_constraints.txt`（锁定 `torch==<ver>` 与 `torchaudio==<ver>`）和 `qwen-audio-venv/provider_state.json`（记录 `provider: "cuda" | "cpu"`、`torch_version`、`cuda_available`）；
  2. 带 `-c torch_constraints.txt --override overrides.txt` 安装 `qwen-asr`、`qwen-tts`、`av`（尊重用户 `pypi_mirror` 设置）。
  - 若无 NVIDIA GPU（如 AMD / Intel / 核显），则第一步装 CPU 版 `torch` + `torchaudio`（`provider: "cpu"`），不下载数 GB 的 CUDA wheel。
- **`transformers` 精确版本冲突**：`qwen-tts` 的元数据硬锁定 `transformers==4.57.3`，而 `qwen-asr` 硬锁定 `transformers==4.57.6`，直接 `uv pip install qwen-asr qwen-tts` 会触发解析冲突。安装时原子写出 `qwen-audio-venv/overrides.txt`（内容 `transformers==4.57.6`）并传 `--override` 解决。
- **非 WAV 音频解码（`.m4a` / `.webm` / `.ogg` / `.mp3`）**：`soundfile` 无法解码 `.m4a` 与 `.webm`，且新 venv 不再自带 `faster-whisper` 传递依赖的 PyAV。因此在 `mlx-audio-venv` 与 `qwen-audio-venv` 中显式安装 `av`（PyAV 内置 `libavcodec`，无需用户装系统 `ffmpeg`）；`qwen_audio_helper.py` 在转写或参考音频进入 Qwen 模型前，先用 `av` 将非标准 WAV 统一重采样解码为临时 PCM `.wav`（结束后 `finally` 清理），从而同时兼容现有 `DialogPickAudioFile` 全部 6 种扩展名（`wav/mp3/m4a/flac/ogg/webm`）并规避上游对 `sox.exe` 的子进程依赖。若上游库在 Windows 导入/运行时仍显式调用系统 `sox` 报错，返回清晰的中文排查提示。
- 所有新增 venv 均沿用 `uv` + Python `3.12` + 用户配置的 `pypi_mirror`、`python_install_mirror`、`HF_ENDPOINT`、`HF_TOKEN`、`HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1`。
- `internal/config/paths.go` 中不预先创建 `mlx-audio-venv` 与 `qwen-audio-venv` 空目录，避免干扰 `uv venv` 与就绪检测。
- Windows/macOS 打包脚本继续不内置大模型权重与 PyTorch wheel。

---

## 4. 方案对比（Approaches）

| 维度 | 方案 A（已选定） | 方案 B（未选） | 方案 C（未选） |
| --- | --- | --- | --- |
| 覆盖范围 | 双端 + 保留 `faster-whisper`/`Kokoro` + 支持 MLX 与官方 HF 权重 | 仅 macOS `mlx-audio` | 双端统一官方 `qwen-asr` + `qwen-tts` |
| 环境隔离 | 新增 `mlx-audio-venv`（macOS）与 `qwen-audio-venv`（Win 主力 / macOS 可选） | 仅新增 `mlx-audio-venv` | 仅新增 `qwen-audio-venv` |
| macOS 体验 | `mlx-community/*` 走 Metal 原生加速；官方 `Qwen/*` 也能兜底跑 | 最快、最省内存，但官方权重需转换/重下 | 依赖重、`transformers` 锁定、Metal 效率不如 MLX |
| Windows 体验 | 官方 `Qwen/*` 直接跑 `qwen-audio-venv`（默认 CPU / CUDA 自动） | 不支持 Qwen 语音 | 支持 |
| 取舍 | 兼容面最全、延续既有 venv 隔离模式、改动适中 | 改动最小但放弃 Windows 与官方 HF 权重 | 最简单但牺牲 Apple Silicon 性能 |

---

## 5. 分模块详细设计

### 5.1 模型能力分类与扫描（`internal/model` & `internal/server`）
- **无数据库迁移**：不改动 `models` 表；在 `ModelRecord` 结构体增加运行时推导字段：
  - `Capability string`（JSON: `capability`）：`"llm" | "vlm" | "asr" | "tts"`
  - `TTSModelType string`（JSON: `tts_model_type`）：`"" | "custom_voice" | "voice_design" | "base"`
  - `TTSSpeakers []string`（JSON: `tts_speakers,omitempty`）：若 `config.json` 的 `talker_config.spk_id` 为对象映射则提取键名并排序返回，缺失时留空（由前端回退到已知内置音色建议或允许手动输入）。
- **分类规则**（集中放在 `internal/model/scanner.go` 的 `InspectModelCapability(modelDir string)`，并导出 `IsVLMConfig(modelDir string) bool` 供 `internal/server/vlm.go` 复用，消除重复维护且不产生包循环依赖）：
  1. `model_type == "qwen3_asr"` 或 `architectures` 含 `qwen3asr` → `"asr"`
  2. `model_type == "qwen3_tts"` 或 `architectures` 含 `qwen3tts` → `"tts"`（同时解析顶层 `tts_model_type`）
  3. 命中既有 `vlmModelTypes` / `_vl` 后缀 / `vlmArchTokens` → `"vlm"`
  4. 其余 → `"llm"`
- **手动导入校验放宽**：`inspectModelDir(dirPath, requireTokenizer)` 在 `model_type` 为 `qwen3_asr` 或 `qwen3_tts` 时，放宽根目录 tokenizer 文件强制检查（部分 TTS 权重将 tokenizer 放在子目录如 `speech_tokenizer/`），但仍严格要求有效 `config.json` 与非空 `*.safetensors`。
- **注意**：`listDBModels` 返回数据库记录时，同样动态回填 `Capability`、`TTSModelType`、`TTSSpeakers`、`Format`、`NativeGGUF`，保证应用重启或手动导入后分类始终一致。

### 5.2 路径与环境管理（`internal/config` & `internal/env`）
- **`internal/config/paths.go`**：
  - `Paths` 新增：
    - `MLXAudioVenvDir`：`runtime/mlx-audio-venv`
    - `QwenAudioVenvDir`：`runtime/qwen-audio-venv`
- **`internal/env/env.go` & `internal/env/media_env.go`**：
  - `env.Status` 新增：
    - `MLXAudioVenvReady bool`（`mlx_audio_venv_ready`）
    - `MLXAudioVersion string`（`mlx_audio_version`）
    - `QwenAudioVenvReady bool`（`qwen_audio_venv_ready`）
    - `QwenAudioPackages string`（`qwen_audio_packages`，如 `"qwen-asr, qwen-tts, av"`）
    - `QwenAudioProvider string`（`qwen_audio_provider`，从 `qwen-audio-venv/provider_state.json` 读取，值为 `"" | "cuda" | "cpu" | "mps"`）
    - `QwenAudioProviderMismatch bool`（`qwen_audio_provider_mismatch`，Windows 下已装为 `cpu` 但当前检测到 NVIDIA GPU 或反之时置 `true`，提示可重装切换）
  - `env.Service` 新增互斥锁：`mlxAudioInstallMu`、`qwenAudioInstallMu`。
  - 新增路径方法：`MLXAudioPythonPath()`、`QwenAudioPythonPath()`。
  - 新增构建与安装方法：
    - `BuildMLXAudioVenvCmds(...)` / `EnsureMLXAudioVenv(ctx, pypiMirror, onLog)`（仅 macOS，安装 `mlx-audio`、`soundfile`、`av`）
    - `BuildQwenAudioVenvCmds(...)` / `EnsureQwenAudioVenv(ctx, pypiMirror, onLog)`（双端两步法：先创建 venv；第二步安装 `torch`+`torchaudio`——Windows 检测到 NVIDIA GPU 时用 `ResolveTorchIndexURL("cuda", cudaVersion, cfg.PyTorchIndexURL)` 强制走 CUDA wheel 源，Windows 无 N 卡用 `TorchIndexCPU`，macOS 跟随 `pypiMirror`；探测版本与 `torch.cuda.is_available()` 并原子写入 `torch_constraints.txt`（锁 `torch` 与 `torchaudio`）和 `provider_state.json`；第三步原子写入 `overrides.txt`（`transformers==4.57.6`）后执行 `uv pip install --python <py> -c <torch_constraints.txt> --override <overrides.txt> qwen-asr qwen-tts av`。Windows 下检测到 CUDA 与现有 `provider_state.json` 不一致时支持重装覆盖。）
  - 新增轻量探测（严禁启动时 `import torch`）：
    - `probeMLXAudioVenv(ctx)`（仅 macOS 执行，检查 `mlx-audio`、`soundfile`、`av` 的 `importlib.metadata`）
    - `probeQwenAudioVenv(ctx)`（双端执行，检查 `qwen-asr`、`qwen-tts`、`av` 的 `importlib.metadata`，并直接读取 `qwen-audio-venv/provider_state.json` 填充 `QwenAudioProvider` 与 `QwenAudioProviderMismatch`）
- **`app.go` 新增绑定**：
  - `EnvInstallMLXAudio(pypiMirror string) error`
  - `EnvInstallQwenAudio(pypiMirror string) error`
  - 现有 `ASRTranscribe` / `TTSSynthesize` / `ASRStop` / `TTSStop` 保持签名不变，通过扩展请求结构体字段向后兼容。

### 5.3 Python 辅助脚本（`python/qwen_audio_helper.py`）
自动由 `python/embed.go` 的 `//go:embed *.py` 打包同步。沿用现有 `asr_helper.py` / `tts_helper.py` 的单行 JSON stdout 协议（启动即 `sys.stdout = sys.stderr`，结构化事件写入 `_REAL_STDOUT`）：

1. **子命令 `probe --backend mlx|torch`**：
   - 仅用 `importlib.metadata` / `importlib.util.find_spec`，返回：
     - `{"event":"probe","backend":"mlx","mlx_audio":true,"mlx_audio_version":"...","soundfile":true}`
     - 或 `{"event":"probe","backend":"torch","qwen_asr":true,"qwen_tts":true,"transformers_version":"..."}`
2. **子命令 `asr --backend mlx|torch --model-dir <local_dir> --audio <path> --language <auto|Chinese|English|...> --device <auto|cpu|cuda|mps>`**：
   - 复用音频校验：常规文件、`.wav/.mp3/.m4a/.flac/.ogg/.webm`、`0 < size <= 500 MiB`。
   - **音频预解码辅助函数**：对非标准 PCM `.wav`（或统一经 `av` 解码重采样为 16kHz 单声道临时 `.wav`）先转换为临时文件并在 `finally` 中安全清理，确保 `.m4a` / `.webm` / `.ogg` / `.mp3` 在双端均可稳定喂给 Qwen 引擎且无需系统 `ffmpeg` / `sox`。
   - 校验 `--model-dir` 存在且含 `config.json`。
   - **MLX 分支**：`from mlx_audio.stt import load` → `model = load(model_dir)` → `model.generate(wav_path, language=...)`（`auto` 时不传或传 `None`）。读取 `result.segments`（若存在且非空，逐条 emit `segment` 事件）；若仅返回 `result.text` 而无有效分段时间戳，将整段文本作为单个无时间戳/0-0 文本段 emit 并带 `has_timestamps: false` 标志。
   - **Torch 分支**：`from qwen_asr import Qwen3ASRModel` → 按 `device` 解析：`cpu` 使用 `torch.float32`；`cuda`（或 `auto` 且 `torch.cuda.is_available()`）使用 `bfloat16`/`float16`；macOS `auto` 尝试 `mps` 失败回退 `cpu` 并 emit `warning`。使用 `model.transcribe(audio=wav_path, language=None if auto else lang)`，从返回对象提取 `language`、`text`（及可选 `time_stamps` / `segments`）。
   - 完成后 emit `{"event":"done","text":"...","language":"...","duration_sec":...,"device_used":"...","has_timestamps":true|false,"segments":[...]}`。
3. **子命令 `tts --backend mlx|torch --model-dir <local_dir> --text <text> --output <wav_path> --language <...> --variant <custom_voice|voice_design|base> [--speaker ...] [--instruct ...] [--ref-audio ...] [--ref-text ...] [--device ...]`**：
   - 校验文本非空且长度 `<= 5000` 字符；`base` 变体校验 `--ref-audio` 为常规文件、扩展名 `.wav/.mp3/.m4a/.flac/.ogg/.webm` 且 `<= 50 MiB`（同样通过 `av` 预解码为临时 PCM `.wav` 后再传入，并在 `finally` 中清理）；**`--ref-text` 为选填**（提供时走完整参考音频+逐字稿克隆模式，留空时自动切换 `x_vector_only_mode=True` / 仅音色向量模式并 emit `warning` 提示“未填参考文本，已使用仅音色向量模式，补充逐字稿可提升克隆相似度”）；`voice_design` 变体校验 `--instruct` 非空；`custom_voice` 变体校验 `--speaker` 非空。
   - **MLX 分支**：`from mlx_audio.tts.utils import load_model` → 按 `variant` 分流：
     - `custom_voice` → `model.generate_custom_voice(text=..., speaker=..., language=..., instruct=...)`
     - `voice_design` → `model.generate_voice_design(text=..., language=..., instruct=...)`
     - `base` → `model.generate(text=..., ref_audio=..., ref_text=...)`（`ref_text` 为空时按 `mlx-audio` 实测接口传空或仅传 `ref_audio`；若该版本强制要求 `ref_text`，回退为中文提示请用户填写参考文本）
     - 收集输出波形并转 `float32` numpy 数组，经 `soundfile.write(output_path, wav, sample_rate)` 写入 `.wav`（从 `result.sample_rate` 或默认 `24000` 取采样率）。
   - **Torch 分支**：`from qwen_tts import Qwen3TTSModel` → `from_pretrained(model_dir, device_map=..., dtype=...)`（`auto` 在 Windows 有 CUDA 时选 `cuda:0`，macOS 尝试 `mps` 失败回退 `cpu` 并 emit `warning`，否则 `cpu`）→ 按 `variant` 分流：
     - `custom_voice` → `model.generate_custom_voice(text=..., language=..., speaker=..., instruct=...)`
     - `voice_design` → `model.generate_voice_design(text=..., language=..., instruct=...)`
     - `base` → `model.generate_voice_clone(text=..., language=..., ref_audio=..., ref_text=..., x_vector_only_mode=...)`
     - `soundfile.write(output_path, wavs[0], sr)`。
   - 失败时清理半成品 `.wav` 并 emit `{"event":"error","message":"中文可读错误"}`。
   - 成功后 emit `{"event":"done","output_path":"...","sample_rate":...,"duration_sec":...,"samples":...,"device_used":"..."}`（若有告警则此前已 emit `{"event":"warning","message":"..."}`）。

> *备注（实现前须核对）*：`mlx-audio` 与 `qwen-asr` / `qwen-tts` 处于快速迭代期，具体函数签名（如 `model.transcribe` 参数名、`mlx_audio.tts.utils.load_model` 对本地目录的返回值、 `Qwen3-TTS` `base` 分支方法名及音频采样率字段）必须在实施时结合安装后的真实包版本核对并由单测桩函数覆盖。

### 5.4 Go 服务层（`internal/media` & `app.go`）
- **`internal/media/service.go`**：
  - 增加模型查询回调 `modelLookupFn func(modelID string) (ModelRef, error)`，其中 `ModelRef` 含 `ID`、`RepoID`、`LocalPath`、`ModelType`、`Format`、`Capability`、`TTSModelType`。
  - 增加 `mlxAudioPythonFn`、`qwenAudioPythonFn` 钩子（默认调用 `envSvc.MLXAudioPythonPath()` / `envSvc.QwenAudioPythonPath()`）。
- **引擎路由函数（单一真相源）**：
  - `resolveQwenAudioRuntime(ref ModelRef, capability string) (pythonPath, backend, helperName string, err error)`：
    - 校验 `ref.Capability == capability`，否则返回中文错误。
    - 校验 `ref.LocalPath` 存在且为目录。
    - 若 `ref.Format == "mlx"`：
      - Windows 直接返回中文错误（提示 MLX 权重仅支持 macOS，请下载官方 `Qwen/*` 仓库）。
      - macOS 检查 `mlx-audio-venv` 就绪，返回 `(mlxAudioPython, "mlx", "qwen_audio_helper.py")`。
    - 若 `ref.Format == "hf"`：
      - 检查 `qwen-audio-venv` 就绪，返回 `(qwenAudioPython, "torch", "qwen_audio_helper.py")`；未安装时返回明确中文引导（macOS 同时提示也可改下 `mlx-community/*` + 安装 `mlx-audio-venv` 获得更快速度）。
- **ASR 请求与结果扩展**（`internal/media/asr.go`）：
  - `ASRRequest` 新增可选字段：`Engine string`（`"" | "faster-whisper" | "qwen3-asr"`）、`ModelID string`。
  - `ASRResult` 新增：`HasTimestamps bool`（JSON: `has_timestamps`；`faster-whisper` 固定为 `true`，`qwen3-asr` 透传脚本结果）。
  - 并发模型不变（最多 1 个活跃 ASR 轻任务，不占重任务互斥锁）。
  - `qwen3-asr` 分支下若 `has_timestamps == false`，`SRT` 返回空字符串（避免产出误导性的全 `00:00:00,000` 字幕）。
- **TTS 请求与结果扩展**（`internal/media/tts.go`）：
  - `TTSRequest` 新增可选字段：`Engine string`（`"" | "kokoro" | "qwen3-tts"`）、`ModelID string`、`Instruct string`、`RefAudioPath string`、`RefText string`、`Device string`（`"" | "auto" | "cpu" | "cuda" | "mps"`）。
  - `TTSResult` 新增可选字段：`DeviceUsed string`（JSON: `device_used,omitempty`）、`Warning string`（JSON: `warning,omitempty`）——TTS 保持请求/响应模式，不新增独立流式事件通道，将子进程 emit 的 `warning` 汇总回传到 `TTSResult.Warning`。
  - `qwen3-tts` 分支：
    - 不依赖 `espeak-ng`；
    - 校验 `Text` 非空且 `<= 5000` 字符；
    - 若 `ref.TTSModelType == "base"`，校验 `RefAudioPath`（常规文件、`.wav/.mp3/.m4a/.flac/.ogg/.webm`、大小 `<= 50 MiB`）；`RefText` **选填**；
    - 若 `ref.TTSModelType == "voice_design"`，校验 `Instruct` 非空；
    - `Device` 为空时：`mlx` 传 `"auto"`（Metal），`hf` 默认传 `"auto"`（Windows 装有 CUDA 则用 `cuda`，macOS 尝试 `mps` 失败回退 `cpu`，无 N 卡则走 `cpu`）；
    - 输出路径仍在 `s.paths.TTSOutputsDir`，继续复用 `SaveWAVCopy` 安全导出；
    - 并发模型不变（最多 1 个活跃 TTS 轻任务）。
- **后端能力守卫（防误启动）**：
  - `internal/server/service.go` `Start()` / `lookupModel` 读取模型目录后校验 `model.InspectModelCapability(modelPath)`：若为 `asr` 或 `tts`，直接拒绝并返回中文错误（“所选模型为语音模型（ASR/TTS），请在「语音工具」页面使用，不能作为聊天 API 服务启动。”）。
  - `internal/train/service.go` 启动训练任务前同样校验所选底座模型不为 `asr` / `tts`，防止绕过前端直接传语音模型 ID。
- **默认语言映射**（我的设计决策）：
  - `qwen3-asr`：`auto` / `Chinese` / `English` / `Cantonese` / `Japanese` / `Korean` 等；
  - `qwen3-tts`：`Auto` / `Chinese` / `English` / `Japanese` / `Korean` 等（具体按所选模型 `config.json` 或安全默认白名单校验）。

### 5.5 前端界面（`VoiceView.vue`、`ModelsView.vue`、`ApiChatView.vue`、`SettingsView.vue`）
- **`frontend/src/stores/env.ts`、`frontend/src/stores/models.ts` & `wails.ts`**：
  - `env.ts` 增加 `mlxAudioReady`、`qwenAudioReady`、`qwenAudioProvider`、`qwenAudioProviderMismatch`、`installingMLXAudio`、`installingQwenAudio` 及 `installMLXAudio` / `installQwenAudio` 方法。
  - `models.ts` 增加派生计算属性：`chatModels`（`capability === 'llm' || capability === 'vlm'`）、`asrModels`（`capability === 'asr'`）、`ttsModels`（`capability === 'tts'`），供各页面统一复用，避免新下载的语音模型（`created_at DESC` 排第一）抢占 `localModels[0]` 默认选中项。
  - 更新 `ASRRequest` / `ASRResult` / `TTSRequest` / `TTSResult` / `ModelRecord` / `EnvStatus` DTO（同步重新生成 `frontend/wailsjs/`）。
- **`frontend/src/views/VoiceView.vue`**：
  - **ASR Tab**：
    - 顶部增加「识别引擎」切换：`faster-whisper（内置规格）` / `Qwen3-ASR（本地模型）`。
    - 切到 `Qwen3-ASR` 时：
      - 展示本地模型下拉框（读取 `modelsStore.asrModels`）；若列表为空，提供快捷跳转按钮去「模型库 → 推荐与搜索」搜 `Qwen3-ASR`；
      - 按所选模型的 `format` 判断所需环境（`mlx` → `mlx-audio-venv`，`hf` → `qwen-audio-venv`），未安装或存在 `qwenAudioProviderMismatch`（如检测到 N 卡但装成了 CPU 版）时显示一键安装/切换横幅；
      - 设备选项随引擎动态调整：切到 `Qwen3-ASR` 且 `format === 'mlx'` 时隐藏设备下拉（固定显示“Apple Silicon (Metal)”）；切到 `Qwen3-ASR` 且 `format === 'hf'` 时默认 `auto`（文案改为“自动（CUDA / MPS 优先，异常平滑回退 CPU）”并去掉 Whisper 专用的 `int8` 字样）；切回 `faster-whisper` 恢复原默认值 `cpu`。
      - 若转写完成且 `has_timestamps === false`，禁用「导出 SRT」按钮并加 tooltip 说明“当前 Qwen3-ASR 引擎未返回精确时间戳，暂仅支持复制/导出 TXT”。
  - **TTS Tab**：
    - 顶部增加「合成引擎」切换：`Kokoro（中英轻量）` / `Qwen3-TTS（本地模型）`。
    - 切到 `Qwen3-TTS` 时：
      - **隐藏** `espeak-ng` 缺失警告横幅与拦截；
      - 展示本地模型下拉框（读取 `modelsStore.ttsModels`），未安装对应环境或 `qwenAudioProviderMismatch` 时显示一键安装/切换横幅；
      - `format === 'hf'` 时显示简洁的设备下拉（默认 `auto` / 可选 `cpu`），`format === 'mlx'` 时固定 Apple Silicon Metal；若 `TTSResult.warning` 非空，在试听卡片上方展示 `banner-warn` 提示（如回退 CPU 或仅音色向量模式提示）；
      - 按所选模型的 `tts_model_type` 动态展示参数区：
        - `custom_voice`：语言下拉 + 预设音色下拉（优先用 `m.tts_speakers`，空则提供可输入/默认列表）+ 可选语气/情绪指令（`instruct`）；
        - `voice_design`：语言下拉 + 必填「音色描述（instruct）」文本框；
        - `base`：语言下拉 + 必填参考音频文件选择（复用 `DialogPickAudioFile`）+ **选填**参考文本输入框（`ref_text`，附提示：“填写参考音频逐字稿效果更好；留空将使用仅音色向量模式”）；
      - 隐藏 Kokoro 专用语速滑块（避免参数静默失效）。
- **`frontend/src/views/ModelsView.vue`**：
  - 本地模型列表「架构 / 精度」列增加彩色能力标签：`LLM`、`VLM 识图`、`ASR 语音识别`、`TTS 语音合成`（TTS 附加 `CustomVoice` / `VoiceDesign` / `Base`）。
  - 修正第 651 行搜索页提示文案为：`按下载量排序；支持语言模型微调/对话、VLM 识图对话，以及已适配的 Qwen3-ASR / Qwen3-TTS 本地语音推理`。
  - 操作列保留简洁：对 `asr` / `tts` 模型禁用「用于训练」与「导出」并提示“语音模型暂不支持微调/导出”。
- **全局过滤 `asr` / `tts` 模型（防默认项被抢占）**：
  - `frontend/src/views/ApiChatView.vue`：模型下拉框改用 `modelsStore.chatModels`（排除 `asr` / `tts`），并对 `vlm` 模型显示 `（识图）` 标识。
  - `frontend/src/views/TrainView.vue`、`ExportView.vue`、`AdaptersView.vue`、`DatasetsView.vue`：底座模型下拉框与默认选中 `localModels[0]` 的位置统一改用 `modelsStore.chatModels`（避免新下载的 Qwen3-ASR / Qwen3-TTS 成为第一条默认模型）。
- **`frontend/src/views/SettingsView.vue`**：
  - 新增「Qwen 语音环境」卡片：
    - macOS 展示 `mlx-audio-venv`（主力，Metal 加速）与 `qwen-audio-venv`（可选，用于直接运行官方 `Qwen/*` HF 权重）；
    - Windows 展示 `qwen-audio-venv`（显示当前识别到的后端标签：`CUDA` / `CPU`；若检测到 NVIDIA GPU 但已装为 CPU 版或相反，显示「切换为 CUDA/CPU 重装」按钮）。

---

## 6. 留给实现阶段的决策（我的默认选择）

1. **默认引擎**：ASR / TTS 页面仍默认选中 `faster-whisper` / `Kokoro` 以保持零回归；若用户仅安装了 Qwen 环境且本地有对应 Qwen 模型，也可手动切换（后续记忆上次选择属于小优化，本期不做）。
2. **`qwen-audio-venv` 的 `overrides.txt`**：由 Go 代码在安装时原子写出 `transformers==4.57.6`，不依赖仓库外的手动配置文件。
3. **环境变量透传**：运行 `qwen_audio_helper.py` 时透传 `HF_ENDPOINT`、`HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1` 与可选 `HF_TOKEN`，同时设 `HF_HUB_OFFLINE=1` 避免本地目录推理时意外联网重新下载权重（若缺分片直接报错提示）。
4. **音色兜底**：`CustomVoice` 若 `config.json` 未给出 `talker_config.spk_id`，在 `qwen_audio_helper.py` 或前端用可编辑输入框/实测确认的内置音色清单兜底。
5. **macOS `mlx-audio` 下载后的 `config.json` 差异**：实施时需实测确认 `mlx-community/Qwen3-ASR-*` 与 `mlx-community/Qwen3-TTS-*` 的 `config.json` 中 `model_type` 与 `tts_model_type` 字段名是否与官方 `Qwen/*` 一致；如有差异在 `InspectModelCapability` 中补齐别名。

---

## 7. 验证策略

- **Go 单元测试（TDD）**：
  - `internal/model/scanner_test.go`：覆盖 `llm` / `vlm` / `asr`（`qwen3_asr`）/ `tts`（`qwen3_tts` 含 `custom_voice` / `voice_design` / `base` 与 `spk_id` 提取）分类、手动导入放宽 tokenizer 规则。
  - `internal/env/media_env_test.go`：覆盖 `BuildMLXAudioVenvCmds`、`BuildQwenAudioVenvCmds`（覆盖 Windows CUDA / Windows CPU / macOS 三分支，校验 `torch`+`torchaudio` 同源安装、`-c torch_constraints.txt` 与 `--override overrides.txt` 内容 `transformers==4.57.6`、`av` 安装项）、`provider_state.json` 读取与不匹配判定、`probe` JSON 解析。
  - `internal/media/service_test.go`（及新增 qwen 用例）：覆盖路由 matrix（`mlx` on macOS → `mlx-audio-venv`、`hf` on Win/macOS → `qwen-audio-venv`、`mlx` on Win → 拦截）、非法 `model_id` / 错配 `capability` 拦截、`ref_audio_path` 扩展名/大小校验、`base` 模式 `ref_text` 选填、`TTSRequest.Device` / `TTSResult.Warning` 透传、`has_timestamps=false` 时不生成误导性 SRT、取消进程清理。
  - `internal/server` & `internal/train`：覆盖拒绝启动/训练 `asr` 与 `tts` 模型。
- **Python 单元测试**：
  - 新增 `python/test_qwen_audio_helper.py`：桩测试 `probe`、非 WAV 音频 `av` 预解码与临时文件清理、`asr`（mlx/torch 双分支、有无时间戳、MPS/CUDA 回退 CPU）、`tts`（三种 variant 参数校验、`base` `ref_text` 留空回退 `x_vector_only_mode` 与告警、输出 JSON 协议、失败清理半成品 WAV）。
- **前端校验与构建**：
  - `npm --prefix frontend run type-check && npm --prefix frontend run build` 通过。
- **回归测试**：
  - `go test -timeout 60s ./...` 通过。
- **真机冒烟验证（若本地已安装对应 venv 与模型）**：
  - 用用户本机已下载的 `Qwen3-ASR` 与 `Qwen3-TTS` 模型各跑通一次真实转写/合成。
