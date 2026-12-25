# TuneDesk 搜索下载体积筛选与多模态本地推理（ASR / TTS / VLM 识图）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 TuneDesk 补齐模型搜索的「估算下载体积」筛选，并新增跨平台独立隔离的本地 ASR（`faster-whisper`）、TTS（`kokoro` 中英文播报）推理工作台及聊天页 VLM 识图（macOS `mlx-vlm`、Windows `transformers`）能力。

**Architecture:** 复用项目现有的「Go 服务层 + SQLite + Wails v2 + 独立 `uv` 虚拟环境 + 单行 JSON stdout Python helper」架构。`asr-venv`、`tts-venv` 与 macOS `vlm-venv` 独立隔离，不污染 `mlx-venv` 与 `torch-venv`；ASR/TTS 作为轻任务运行（各限 1 个并发，取消句柄由 `internal/media.Service` 管理并接入 `app.go` 退出清理），VLM 通过 `config.json` 自动路由并在历史消息中以受限路径 + 懒加载 RPC 展示缩略图。

**Tech Stack:** Go 1.27 (`CGO_ENABLED=0`, `modernc.org/sqlite`), Wails v2.17.1, Vue 3 + Pinia + TypeScript, Python 3.12 (`uv`), `faster-whisper`, `kokoro>=0.9.4` + `misaki[zh]` + `soundfile`, `mlx-vlm` (macOS), `transformers` + `pillow` (Windows).

**Spec:** [2026-12-25-multimodal-asr-tts-vlm-design.md](file:///Users/yangshun/WebstormProjects/xianyu-ruanjian/mlx-lm客户端/docs/superpowers/specs/2026-12-25-multimodal-asr-tts-vlm-design.md)

## Global Constraints

- 严禁污染 `mlx-venv` 与 `torch-venv`：ASR、TTS、macOS VLM 各自使用独立虚拟环境；Windows `torch-venv` 的 `pillow` 仅通过带 `-c torch_constraints.txt` 的按需补装接口安装，不修改既有 `torchHFCorePackages`。
- 严守 `trust_remote_code=False`；ASR/TTS/VLM 安装与权重下载统一注入 `HF_ENDPOINT`、`HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1` 与可选 `HF_TOKEN`（绝不回显 Token）。
- `misaki[zh]` 必须作为独立 argv 元素传给 `uv pip install`，禁止经由 shell 字符串拼接。
- 音频上传校验扩展名（`wav`/`mp3`/`m4a`/`flac`/`ogg`/`webm`）与上限 `500 MiB`；图片上传校验扩展名与魔数（`png`/`jpg`/`jpeg`/`webp`）、单张上限 `10 MiB`、单条消息最多 `4` 张；`TTSSaveAudio` 与 `ChatReadImageDataURL` 必须拦截路径穿越。
- TTS 首版仅支持 `z`（中文）/ `a`（美式英语）/ `b`（英式英语），不装日语 `misaki[ja]`；ASR Windows 首版默认 `cpu`（`int8`），`auto` 遇 CUDA 动态库缺失自动回退 CPU。
- 所有新增用户提示与错误消息使用简体中文双层提示（`errorsx.AppError`）；新增页面复用 `app.css` 现有变量与组件。

## Review Focus

- `TTSSaveAudio` / `ChatReadImageDataURL` 传入 `../` 或绝对路径越界时必须拒绝并返回中文错误。
- `ChatSendStream` 在多轮 VLM 会话切回纯文本 LLM 时：纯文本追问必须静默剥离历史图片继续对话，而本轮新附带图片必须拦截提示切换 VLM 模型。
- Windows `asr_helper.py --device auto` 在缺少 `cudnn`/`cublas` DLL 时必须平滑回退 CPU `int8` 并输出 `warning` 事件，而不是崩溃退出。
- `tts_helper.py` 在系统缺少 `espeak-ng` 时必须给出明确的安装指引（macOS `brew install espeak-ng` / Windows 官方 `.msi`），不报晦涩 traceback。
- `vlm_server_helper.py` 与 `torch_server_helper.py` 处理非法 base64 / 超大图片 / 缺失临时文件时必须清理临时资源并返回 HTTP 400/500 JSON。

---

### Task 1: 搜索栏补齐「估算下载体积筛选」

**Files:**
- Modify: `python/hf_helper.py`
- Modify: `internal/model/service.go`
- Modify: `internal/model/service_test.go`
- Modify: `app.go`
- Modify: `frontend/wailsjs/go/main/App.d.ts`
- Modify: `frontend/wailsjs/go/main/App.js`
- Modify: `frontend/wailsjs/go/models.ts`
- Modify: `frontend/src/lib/wails.ts`
- Modify: `frontend/src/stores/models.ts`
- Modify: `frontend/src/views/ModelsView.vue`

**Interfaces:**
- Produces:
  - `python/hf_helper.py search --min-bytes <int> --max-bytes <int>`
  - `model.HFSearchOptions` 新增 `MinBytes int64`, `MaxBytes int64`
  - `(*App).ModelSearchHFFiltered(opts model.HFSearchOptions) (model.HFSearchPage, error)`
  - `modelsStore.searchHFPageFiltered(opts)` 与 `ModelsView.vue`「下载体积」下拉框（`all` / `<2GB` / `2~6GB` / `6~12GB` / `>12GB`）

- [ ] **Step 1: 在 `internal/model/service_test.go` 为 `MinBytes`/`MaxBytes` 透传补充失败用例**
  - 断言 `HFSearchOptions{Category: "text-generation", MinBytes: 2*1024*1024*1024+1, MaxBytes: 6*1024*1024*1024}` 透传 `--min-bytes` 与 `--max-bytes`。
- [ ] **Step 2: 运行 `go test ./internal/model -run TestSearchHFPageFiltered` 确认红灯**
- [ ] **Step 3: 更新 `python/hf_helper.py`、`internal/model/service.go` 与 `app.go`**
  - `hf_helper.py` 在 `has_size_filter = min_params > 0 or max_params > 0 or min_bytes > 0 or max_bytes > 0` 时扩大扫描窗口至 `500..1000`，跳过 `est_size_bytes <= 0` 或越界条目。
  - `ModelSearchHFFiltered` 改接单一结构体 `model.HFSearchOptions`（保留 `ModelSearchHFPage` 兼容）。
- [ ] **Step 4: 更新 `wails.ts`、`models.ts`、`wailsjs/` 与 `ModelsView.vue`（新增下载体积下拉框与重置逻辑）**
- [ ] **Step 5: 运行 `go test -timeout 30s ./internal/model`、`python3` 桩测试（覆盖体积单独筛选与参数量+体积组合筛选）以及 `npm --prefix frontend run type-check`**

---

### Task 2: 路径与独立运行环境层（`asr-venv` / `tts-venv` / `vlm-venv` / `espeak-ng` / `pillow`）

**Files:**
- Modify: `internal/config/paths.go`
- Modify: `internal/config/paths_platform_test.go`
- Modify: `internal/env/env.go`
- Create: `internal/env/media_env.go`
- Create: `internal/env/media_env_test.go`

**Interfaces:**
- Produces:
  - `config.Paths`: `ASRVenvDir`, `ASRModelsDir`, `TTSVenvDir`, `TTSModelsDir`, `TTSOutputsDir`, `VLMVenvDir`, `ChatImagesDir`
  - `env.Status`: `ASRVenvReady`, `ASRPackages`, `TTSVenvReady`, `TTSPackages`, `EspeakFound`, `EspeakPath`, `VLMVenvReady`, `VLMVersion`, `TorchPillowReady`
  - `env.BuildASRVenvCmds`, `env.BuildTTSVenvCmds`, `env.BuildVLMVenvCmds`, `env.BuildTorchPillowCmds`
  - `(*env.Service).EnsureASRVenv`, `EnsureTTSVenv`, `EnsureVLMVenv`, `EnsureTorchPillow`, `FindEspeakNGForOS`, `ASRPythonPath`, `TTSPythonPath`, `VLMPythonPath`

- [ ] **Step 1: 在 `internal/env/media_env_test.go` 编写失败测试**
  - 覆盖 4 组 `Build*Cmds`（验证 `misaki[zh]` 作为独立 argv 元素、清华源开关、`UV_PYTHON_INSTALL_MIRROR`、`-c torch_constraints.txt` 防覆盖 `torch`）、`FindEspeakNGForOS` 以及 `config/paths_platform_test.go` 新路径断言。
- [ ] **Step 2: 运行 `go test -timeout 30s ./internal/config ./internal/env -run "TestPathsForPlatform|TestMediaEnv|TestBuildASR|TestBuildTTS|TestBuildVLM|TestBuildTorchPillow|TestFindEspeak"` 确认红灯**
- [ ] **Step 3: 扩展 `internal/config/paths.go`（同步 `EnsureDirs` 仅创建产物/模型父目录，不提前创建空 venv）并实现 `internal/env/media_env.go` 与 `internal/env/env.go` 的 `Status`/探测接线（均带 `probeTimeout = 15s`）**
- [ ] **Step 4: 重新运行 Step 2 测试与 `go test -timeout 30s ./internal/config ./internal/env`（需放行回环端口）确认绿灯**

---

### Task 3: Python 音频辅助脚本（`asr_helper.py` & `tts_helper.py`）

**Files:**
- Create: `python/asr_helper.py`
- Create: `python/tts_helper.py`
- Create: `python/test_media_helpers.py`

**Interfaces:**
- Produces:
  - `asr_helper.py probe` -> `{"event":"probe","faster_whisper":bool}`
  - `asr_helper.py transcribe --audio <path> --model <tiny|base|small|medium|large-v3-turbo> --language <auto|zh|en|ja> --device <auto|cpu|cuda> --cache-dir <dir>` -> 流式 `progress` / `warning` / `segment` / `done` / `error`
  - `tts_helper.py probe` -> `{"event":"probe","kokoro":bool,"soundfile":bool,"espeak_found":bool,"espeak_path":str}`
  - `tts_helper.py synthesize --text <text> --voice <id> --lang <z|a|b> --speed <0.7..1.5> --output <wav_path>` -> `progress` / `done` / `error`

- [ ] **Step 1: 编写 `python/test_media_helpers.py` 失败测试（纯标准库 + stub）**
  - 覆盖：ASR 扩展名/大小（`>500 MiB`）校验、`--device auto` 缺 CUDA DLL 回退 CPU `int8` 并发射 `warning`、segment/done 事件协议；TTS 空文本/`>5000` 字符/`--lang j` 拒绝、`speed` 边界校验、缺失 `espeak-ng` 返回中文安装提示。
- [ ] **Step 2: 运行 `python3 -m unittest python/test_media_helpers.py -v` 确认红灯**
- [ ] **Step 3: 实现 `python/asr_helper.py` 与 `python/tts_helper.py`（开头隔离 stdout 至 stderr、设 `HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1`；TTS macOS 设 `PYTORCH_ENABLE_MPS_FALLBACK=1`）**
- [ ] **Step 4: 运行 `python3 -m unittest python/test_media_helpers.py -v` 与 `go test ./python` 确认嵌入和单测全部通过**

---

### Task 4: Go 语音服务层（`internal/media`）与 App 绑定

**Files:**
- Create: `internal/media/service.go`
- Create: `internal/media/asr.go`
- Create: `internal/media/tts.go`
- Create: `internal/media/service_test.go`
- Modify: `app.go`

**Interfaces:**
- Produces:
  - `media.ASRRequest`, `media.ASRSegment`, `media.ASRResult`, `media.TTSRequest`, `media.TTSResult`, `media.TTSVoice`
  - `(*media.Service).Transcribe(ctx, req, onEvent) (ASRResult, error)`, `StopASR()`, `Synthesize(ctx, req) (TTSResult, error)`, `StopTTS()`, `SaveWAVCopy(srcPath, destPath) error`, `StopAll()`, `FormatSRT(segments) string`
  - `app.go` 绑定：`EnvInstallASR`, `EnvInstallTTS`, `EnvInstallVLM`, `EnvInstallTorchPillow`, `ASRTranscribe`, `ASRStop`, `TTSSynthesize`, `TTSStop`, `TTSSaveAudio`, `TTSListVoices`, `DialogPickAudioFile`, `DialogPickImageFiles`，并在 `Shutdown`/`beforeClose` 调 `a.media.StopAll()`

- [ ] **Step 1: 在 `internal/media/service_test.go` 编写失败测试**
  - 覆盖：`FormatSRT` 时间戳格式（跨小时/毫秒进位）、ASR 并发冲突拒绝与取消、TTS `SaveWAVCopy` 拒绝 `../` 越界与目录外路径、TTS 返回有效 `data:audio/wav;base64,...`。
- [ ] **Step 2: 运行 `go test -timeout 30s ./internal/media` 确认红灯**
- [ ] **Step 3: 实现 `internal/media/{service,asr,tts}.go` 并在 `app.go` 接线（通过事件 `media:asr_event` 推送实时分段，使用 `task.Manager` 轻任务记录状态但不占重任务锁）**
- [ ] **Step 4: 运行 `go test -timeout 30s ./internal/media .` 确认通过**

---

### Task 5: Python VLM 服务脚本（`vlm_server_helper.py` & `torch_server_helper.py` 多模态扩展）

**Files:**
- Create: `python/vlm_server_helper.py`
- Modify: `python/torch_server_helper.py`
- Create: `python/test_vlm_helpers.py`

**Interfaces:**
- Produces:
  - `vlm_server_helper.py --model <dir> --host 127.0.0.1 --port <port>`（macOS `mlx-vlm` OpenAI 兼容 HTTP + SSE）
  - `torch_server_helper.py`：`is_vlm_model_dir(model_path) -> bool`、`parse_multimodal_messages(messages) -> (normalized_messages, image_data_urls)`、`validate_chat_messages` 支持 `content` 为文本或 `[{type:"text"}, {type:"image_url"}]` 数组（保持 `trust_remote_code=False` 与 DirectML FP32 回退）

- [ ] **Step 1: 编写 `python/test_vlm_helpers.py` 失败测试**
  - 覆盖：识别 `qwen2_5_vl` / `llava` / `gemma3` 与纯文本 `qwen2`、解析合法/非法 base64 `data:image/png;base64,...`、超 `10 MiB` 拒绝、异常时临时图片文件必清理。
- [ ] **Step 2: 运行 `python3 -m unittest python/test_vlm_helpers.py -v` 确认红灯**
- [ ] **Step 3: 实现 `python/vlm_server_helper.py` 并扩展 `python/torch_server_helper.py`**
- [ ] **Step 4: 运行 `python3 -m unittest python/test_vlm_helpers.py python/test_torch_helpers.py -v` 确认全部通过**

---

### Task 6: SQLite 迁移 `003_multimodal.sql` 与 Go 聊天服务 VLM 路由/图片处理

**Files:**
- Create: `internal/db/migrations/003_multimodal.sql`
- Modify: `internal/db/db.go`
- Create: `internal/server/vlm.go`
- Create: `internal/server/vlm_test.go`
- Modify: `internal/server/chat_store.go`
- Modify: `internal/server/service.go`
- Modify: `app.go`

**Interfaces:**
- Produces:
  - `chat_messages.attachments_json TEXT`、`ChatAttachment{FileName, MimeType, SizeBytes}`
  - `server.ChatMessage.Attachments []ChatAttachment`、`server.ChatRequest.ImagePaths []string`、`server.Status.IsVLM bool`
  - `server.DetectVLMModel(modelDir string) bool`
  - `(*server.Service).ReadChatImageDataURL(fileName string) (string, error)`
  - `(*App).ChatReadImageDataURL(fileName string) (string, error)`

- [ ] **Step 1: 在 `internal/server/vlm_test.go` 编写失败测试**
  - 覆盖：`003_multimodal.sql` 迁移幂等、`DetectVLMModel` 原生架构识别、校验图片魔数与 `10 MiB` 上限、多轮仅带最近 1 轮（上限 2 张）历史图片、切回纯文本模型时纯文本追问静默剥离历史图片而新传图片被拦截、`ReadChatImageDataURL` 拒绝 `../` 越界、删除会话清理对应图片文件。
- [ ] **Step 2: 运行 `go test -timeout 30s ./internal/db ./internal/server -run "TestVLM|TestMigration|TestReadChatImage"` 确认红灯**
- [ ] **Step 3: 添加 `003_multimodal.sql` 并注册到 `internal/db/db.go`；实现 `internal/server/vlm.go`；更新 `chat_store.go`、`service.go`（macOS VLM 启动 `vlm-venv` + `vlm_server_helper.py`）与 `app.go`**
- [ ] **Step 4: 运行 `go test -timeout 60s ./internal/db ./internal/server`（标注既有 `windows_server_test.go` 竞态）确认新测试全部通过**

---

### Task 7: 前端语音工作台（`VoiceView.vue`）、环境设置卡片与侧边栏导航

**Files:**
- Modify: `frontend/src/stores/app.ts`
- Modify: `frontend/src/stores/env.ts`
- Create: `frontend/src/stores/voice.ts`
- Create: `frontend/src/views/VoiceView.vue`
- Modify: `frontend/src/components/Sidebar.vue`
- Modify: `frontend/src/App.vue`
- Modify: `frontend/src/views/SettingsView.vue`
- Modify: `frontend/src/lib/wails.ts`
- Modify: `frontend/wailsjs/go/main/App.d.ts`
- Modify: `frontend/wailsjs/go/main/App.js`
- Modify: `frontend/wailsjs/go/models.ts`

- [ ] **Step 1: 同步 `wailsjs/` 与 `wails.ts` 新增的全部绑定与类型定义（ASR/TTS/VLM/Pillow）**
- [ ] **Step 2: 扩展 `stores/app.ts`（新增 `'voice'` 路由）、`stores/env.ts`（ASR/TTS/VLM/Espeak/Pillow 状态与安装动作），新增 `stores/voice.ts`**
- [ ] **Step 3: 创建 `VoiceView.vue`（Tab 1「语音转文字」：安装引导、选文件、规格/语言、实时分段、复制/导出 TXT & SRT；Tab 2「文字转语音」：安装引导与 `espeak-ng` 提示、音色/语速、`<audio controls>` 试听与保存 WAV）**
- [ ] **Step 4: 接入 `Sidebar.vue`（「语音工具」）、`App.vue` 路由与标题、`SettingsView.vue`（`asr-venv`、`tts-venv`、macOS `vlm-venv` / Windows `pillow` 补装卡片）**
- [ ] **Step 5: 运行 `npm --prefix frontend run type-check` 确认零错误**

---

### Task 8: 前端聊天页 VLM 识图 UI（`ApiChatView.vue`）与全量回归验证

**Files:**
- Modify: `frontend/src/stores/chat.ts`
- Modify: `frontend/src/views/ApiChatView.vue`

- [ ] **Step 1: 扩展 `stores/chat.ts` 支持 `image_paths` 传递、模型 `is_vlm` 状态与按需缓存图片缩略图 data URL**
- [ ] **Step 2: 更新 `ApiChatView.vue`：服务状态栏展示「识图模型 (VLM)」标识；Windows 缺 `pillow` 时展示一键补装提示；输入框旁增加「上传图片」按钮、缩略图预览与移除；历史消息懒加载缩略图并支持点击弹窗查看大图；含图会话切回纯文本模型发送纯文本时显示轻提示**
- [ ] **Step 3: 运行 `npm --prefix frontend run type-check && npm --prefix frontend run build` 确认通过**
- [ ] **Step 4: 运行全量后端与 Python 校验：`go test -timeout 60s ./...`、`python3 -m unittest python/test_media_helpers.py python/test_vlm_helpers.py python/test_torch_helpers.py -v`，并如实汇总任何既有失败测试**

---

## Self-Review 核对记录

1. **Spec 覆盖**：下载体积筛选 → Task 1；ASR 隔离环境/脚本/Go 服务/UI → Task 2/3/4/7；TTS 隔离环境/脚本/`espeak-ng`/Go 服务/UI → Task 2/3/4/7；VLM `vlm-venv`/`torch_server_helper`/迁移/路径校验/懒加载 UI → Task 2/5/6/7/8。无遗漏。
2. **类型一致性**：`HFSearchOptions`、`ChatAttachment`、`ImagePaths`、`ReadChatImageDataURL`、`SaveWAVCopy`、`ASRVenvDir`/`TTSVenvDir`/`VLMVenvDir`/`ChatImagesDir` 前后命名一致。
3. **Review Focus 覆盖**：所有 5 项边界均已写入对应 Task 的 Step 1 测试项中。
