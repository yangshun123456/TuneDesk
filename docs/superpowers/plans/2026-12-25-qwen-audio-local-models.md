# 本地 Qwen3-ASR / Qwen3-TTS 接入与多模态模型分类实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 TuneDesk 直接使用本地模型库中已下载的 `Qwen3-ASR`（`qwen3_asr`）和 `Qwen3-TTS`（`qwen3_tts`，含 `custom_voice` / `voice_design` / `base`），完善 `LLM / VLM / ASR / TTS` 全局分类与防误选守卫，并按平台/格式隔离 `mlx-audio-venv` 与 `qwen-audio-venv`（Windows 兼容 NVIDIA CUDA）。

**Architecture:** 复用项目现有「Go 控制面 + 独立 `uv` venv + 单行 JSON stdout Python 辅助脚本」模式。无 SQLite 迁移：在 `internal/model` 动态推导模型能力与 TTS 变体；`internal/env` 新增 `mlx-audio-venv`（macOS Metal）与 `qwen-audio-venv`（Windows 两步 CUDA/CPU 安装，macOS 可选）；`internal/media` 按 `model_id` 查表解析本地路径并路由至 `python/qwen_audio_helper.py`；前端 `modelsStore.chatModels` 统一过滤非语音模型，`VoiceView` 按引擎与变体动态渲染。

**Tech Stack:** Go 1.x / Wails v2、Vue 3 + TypeScript + Pinia、Python 3.12 + `uv`、`mlx-audio`、`qwen-asr`、`qwen-tts`、`transformers==4.57.6`（`--override`）、`av`（PyAV）、`soundfile`、`unittest`、`go test`、`vite`/`vue-tsc`。

**Spec:** [2026-12-25-qwen-audio-local-models-design.md](../specs/2026-12-25-qwen-audio-local-models-design.md)

## Global Constraints

- 严禁污染 `mlx-venv`、`torch-venv`、`asr-venv`、`tts-venv`、`vlm-venv`；新依赖必须隔离在 `runtime/mlx-audio-venv` 与 `runtime/qwen-audio-venv`。
- 严禁修改 SQLite `models` 表结构；`capability`、`tts_model_type`、`tts_speakers` 一律运行时从 `config.json` 动态推导。
- 严禁信任前端传入的原始模型目录路径；Go 层一律按 `model_id` 查 SQLite `models` 表获取 `local_path` 并校验 `capability` / `format`。
- 严禁在 `env.Detect()` 启动探测中 `import torch` / `mlx_audio` / `qwen_asr` / `qwen_tts`；沿用 `probeTimeout = 15s`。
- `qwen-audio-venv` 必须通过 `--override overrides.txt`（内容 `transformers==4.57.6`）解决 `qwen-tts`（`==4.57.3`）与 `qwen-asr`（`==4.57.6`）精确版本冲突；Windows CUDA 必须同时安装同源 `torch` 与 `torchaudio` 并写入 `torch_constraints.txt`。
- `mlx-audio-venv` 与 `qwen-audio-venv` 均显式安装 `av`（PyAV）用于非 WAV（`.m4a`/`.webm`/`.ogg`/`.mp3`）预解码；`internal/config/paths.go` 不预先创建空 venv 目录。
- 向后兼容：`ASRRequest.Engine` / `TTSRequest.Engine` 为空时默认走 `faster-whisper` / `kokoro`；`trust_remote_code=False` 策略不变；不泄露 `HF_TOKEN`；运行本地 Qwen 模型时默认设 `HF_HUB_OFFLINE=1`。
- 所有用户可见错误、横幅与日志文案使用简体中文（`errorsx.AppError` 双层错误）。

## Review Focus

1. 损坏/非对象 `config.json` 或 `talker_config.spk_id` 含非字符串/空键名时，`InspectModelCapability` 不得 panic 或误分类，须安全回退 `capability="llm"` 与空 `TTSSpeakers`（Task 1 测试覆盖）。
2. Windows 下 `qwen-audio-venv` 从 `cpu` 切换重装为 `cuda`（或反之）时，即使 `python.exe` 已存在，也必须重新执行 `torch`+`torchaudio` 安装与 `provider_state.json` 更新，不能跳过 Step 2（Task 2 测试覆盖）。
3. `qwen_audio_helper.py` 中 `av` 预解码成功但推理中途抛出异常（或 `soundfile.write` 失败）时，`finally` 必须删除解码产生的临时 `.wav` 和半成品输出 `.wav`（Task 3 测试覆盖）。
4. `model_id` 不存在、对应本地目录已移动、`asr` 模型被误传给 `tts`、`mlx` 模型在 Windows 被调用、或 `ref_audio_path` 超 50 MiB/扩展名非法时，Go 层必须在拉起 Python 前拦截并返回中文 `errorsx.AppError`（Task 4 测试覆盖）。
5. 用户仅下载了 `Qwen3-ASR` / `Qwen3-TTS` 而无任何 LLM/VLM 时，`modelsStore.chatModels` 为空，5 个聊天/训练/导出/适配器/数据集视图不得回退取 `localModels[0]`，且后端 `server.Service.Start` / `train.Service.Start` 拒绝 `asr`/`tts`（Task 1 测试 + Task 6 类型与构建覆盖）。

---

## File Structure

| 文件 | 变更类型 | 职责 |
| --- | --- | --- |
| `internal/model/scanner.go` | Modify | 新增能力分类常量、`InspectModelCapability`、`IsVLMConfig`、`ModelRecord` 动态字段，放宽 Qwen 语音手动导入 tokenizer 校验 |
| `internal/model/service.go` | Modify | `upsertModelRecord`、`listDBModels` 回填 `Capability` / `TTSModelType` / `TTSSpeakers` |
| `internal/server/vlm.go` | Modify | `DetectVLMModel` 委托给 `model.IsVLMConfig`，保持单一真相源 |
| `internal/server/service.go` | Modify | `Start()` 拒绝 `asr` / `tts` 模型 |
| `internal/train/service.go` | Modify | `Start()` 拒绝 `asr` / `tts` 底座模型 |
| `internal/config/paths.go` | Modify | 新增 `MLXAudioVenvDir`、`QwenAudioVenvDir` |
| `internal/env/env.go` | Modify | `Status` 新字段、安装互斥锁、`Detect()` 集成轻量探测 |
| `internal/env/media_env.go` | Modify | `BuildMLXAudioVenvCmds`、`BuildQwenAudioVenvCmds`（两步 CUDA/CPU）、`Ensure*`、`probe*`、`provider_state.json` / `overrides.txt` / `torch_constraints.txt` |
| `python/qwen_audio_helper.py` | Create | `probe`、`asr`、`tts` 单行 JSON stdout 辅助脚本（含 `av` 预解码、`mlx`/`torch` 双分支、回退告警） |
| `python/test_qwen_audio_helper.py` | Create | `qwen_audio_helper.py` 桩测试 |
| `internal/media/service.go` | Modify | `ModelRef`、`SetModelLookup`、`mlxAudioPythonFn`/`qwenAudioPythonFn`、`resolveQwenAudioRuntime` |
| `internal/media/asr.go` | Modify | `Engine`/`ModelID`/`HasTimestamps`、路由 `qwen3-asr`、`has_timestamps=false` 时不生成 SRT |
| `internal/media/tts.go` | Modify | `Engine`/`ModelID`/`Instruct`/`RefAudioPath`/`RefText`/`Device`、`DeviceUsed`/`Warning`、路由 `qwen3-tts` |
| `app.go` | Modify | 注入 `mediaSvc.SetModelLookup`，新增 `EnvInstallMLXAudio`、`EnvInstallQwenAudio` |
| `frontend/wailsjs/*` | Modify | 同步新增 RPC 绑定与 DTO 类型 |
| `frontend/src/lib/wails.ts` | Modify | 导出新方法与更新 DTO |
| `frontend/src/stores/{env,models,voice}.ts` | Modify | 新环境状态与操作、`chatModels`/`asrModels`/`ttsModels`、语音请求与告警状态 |
| `frontend/src/views/{VoiceView,ModelsView,SettingsView,ApiChatView,TrainView,ExportView,AdaptersView,DatasetsView}.vue` | Modify | 语音引擎与变体 UI、能力标签与文案修正、设置页新卡片、全局 `chatModels` 过滤 |

---

### Task 1: 模型能力分类、手动导入放宽与后端能力守卫

**Files:**
- Modify: `internal/model/scanner.go:34-481`
- Modify: `internal/model/service.go:921-1005`
- Modify: `internal/server/vlm.go:40-124`
- Modify: `internal/server/service.go:289-300`
- Modify: `internal/train/service.go:128-165`
- Test: `internal/model/scanner_test.go`, `internal/server/vlm_test.go`, `internal/train/service_test.go`

**Interfaces:**
- Produces:
  - `model.CapabilityLLM = "llm"`, `model.CapabilityVLM = "vlm"`, `model.CapabilityASR = "asr"`, `model.CapabilityTTS = "tts"`
  - `model.ModelCapabilityInfo{Capability string, TTSModelType string, TTSSpeakers []string}`
  - `model.InspectModelCapability(modelDir string) ModelCapabilityInfo`
  - `model.IsVLMConfig(modelDir string) bool`
  - `model.ModelRecord` 新增字段：`Capability string`, `TTSModelType string`, `TTSSpeakers []string`（JSON tags: `capability`, `tts_model_type`, `tts_speakers,omitempty`）
  - 错误码：`unsupported_model_capability`（在 `server.Service.Start` 与 `train.Service.Start` 拒绝 `asr` / `tts` 时返回）

- [ ] **Step 1: 编写失败的单元测试**

  在 `internal/model/scanner_test.go`、`internal/server/vlm_test.go`、`internal/train/service_test.go` 分别补充：
  - `TestInspectModelCapability`: 构造临时目录验证：
    - `{"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"]}` → `Capability == "asr"`, `TTSModelType == ""`
    - `{"model_type":"qwen3_tts","tts_model_type":"custom_voice","talker_config":{"spk_id":{"vivian":1,"serena":2,"bad":"ignored"}}}` → `Capability == "tts"`, `TTSModelType == "custom_voice"`, `TTSSpeakers == []string{"serena","vivian"}`（仅保留非空键且值为数值的条目，字典序排序）
    - `{"model_type":"qwen3_tts","tts_model_type":"voice_design"}` 与 `"base"` → 对应 `TTSModelType`
    - `{"model_type":"qwen2_5_vl"}` → `Capability == "vlm"`, `IsVLMConfig == true`
    - `{"model_type":"qwen2"}` → `Capability == "llm"`, `IsVLMConfig == false`
    - 损坏 JSON（`"{bad"`）和数组 JSON（`"[]"`) → `Capability == "llm"`, `TTSSpeakers == nil`, 无 panic
  - `TestInspectModelDirQwenAudioWithoutRootTokenizer`: 只有 `config.json`（`qwen3_tts`）和 `model.safetensors`（无根目录 tokenizer 文件）时，`inspectModelDir(dir, true)` 成功；`qwen2` 仍返回缺 tokenizer 错误。
  - `TestServerStartRejectsAudioModel`: 在 `internal/server/vlm_test.go` 验证向 `server.Service.Start` 传入 `qwen3_asr` 和 `qwen3_tts` 模型 ID 时直接返回错误且 `code == "unsupported_model_capability"`（不触发 `startBackendFn`）。
  - `TestTrainStartRejectsAudioModel`: 在 `internal/train/service_test.go` 验证向 `train.Service.Start` 传入 `qwen3_asr` 和 `qwen3_tts` 底座模型 ID 时直接返回错误且 `code == "unsupported_model_capability"`。

- [ ] **Step 2: 运行测试确认失败**

  Run: `go test -v ./internal/model -run "TestInspectModelCapability|TestInspectModelDirQwenAudio" && go test -v ./internal/server -run TestServerStartRejectsAudioModel && go test -v ./internal/train -run TestTrainStartRejectsAudioModel`
  Expected: FAIL（未定义 `InspectModelCapability` / `IsVLMConfig` / 新字段）。

- [ ] **Step 3: 实现能力分类、导入放宽与后端守卫**

  - 将 `internal/server/vlm.go` 的 `vlmModelTypes` 与 `vlmArchTokens` 迁入 `internal/model/scanner.go`，实现 `InspectModelCapability(modelDir string) ModelCapabilityInfo`（优先判定 `qwen3_asr`/`qwen3asr` → `asr`，`qwen3_tts`/`qwen3tts` → `tts` 并读顶层 `tts_model_type` 及 `talker_config.spk_id` 键名，再判定 VLM → `vlm`，否则 `llm`；解析 `talker_config.spk_id` 时仅保留值为数值（`float64` in `encoding/json`）的非空键名并按字典序排序）。
  - 导出 `IsVLMConfig(modelDir string) bool`（返回 `InspectModelCapability(modelDir).Capability == CapabilityVLM`）。
  - 在 `ModelRecord` 增加 `Capability`、`TTSModelType`、`TTSSpeakers` 字段；在 `ScanHFCacheDirsWithDetails`、`upsertModelRecord`、`listDBModels` 调用 `InspectModelCapability` 动态填充。
  - `inspectModelDir(dirPath, requireTokenizer)`：解析 `config.json` 后，若 `parsedCfg.ModelType` 为 `qwen3_asr` 或 `qwen3_tts`（忽略大小写），跳过 `requireTokenizer` 错误。
  - `internal/server/vlm.go`：`DetectVLMModel(modelDir)` 直接调用 `model.IsVLMConfig(modelDir)`（移除重复白名单）。
  - `internal/server/service.go` `Start()`：查得 `modelPath` 后调用 `model.InspectModelCapability(modelPath)`，若为 `asr` 或 `tts`，返回 `errorsx.New("unsupported_model_capability", "所选模型为语音模型（ASR/TTS），请在「语音工具」页面使用，不能作为聊天 API 服务启动。", ...)`.
  - `internal/train/service.go` `Start()`：在 `lookupModel(baseModelID)` 后做同样拦截，返回中文 `errorsx.New("unsupported_model_capability", "所选模型为语音模型（ASR/TTS），暂不支持微调训练，请选择语言模型。", ...)`.

- [ ] **Step 4: 运行测试确认通过**

  Run: `go test -timeout 60s ./internal/model ./internal/server ./internal/train`
  Expected: PASS（若既有 `windows_server_test.go` 存在历史竞态，单独说明）。

- [ ] **Step 5: Commit**

  ```bash
  git add internal/model/scanner.go internal/model/scanner_test.go internal/model/service.go internal/server/vlm.go internal/server/vlm_test.go internal/server/service.go internal/train/service.go internal/train/service_test.go
  git commit -m "feat(model): classify LLM/VLM/ASR/TTS models and reject audio models in server/train"
  ```

---

### Task 2: 路径与隔离的 Qwen 语音虚拟环境管理（含 Windows N 卡两步安装）

**Files:**
- Modify: `internal/config/paths.go:17-95,243-265`
- Modify: `internal/env/env.go:60-135,420-455`
- Modify: `internal/env/media_env.go:18-445`
- Test: `internal/config/paths_platform_test.go`, `internal/env/media_env_test.go`

**Interfaces:**
- Produces:
  - `config.Paths.MLXAudioVenvDir` (`<runtime>/mlx-audio-venv`), `config.Paths.QwenAudioVenvDir` (`<runtime>/qwen-audio-venv`)
  - `env.Status` 新增：`MLXAudioVenvReady bool`, `MLXAudioVersion string`, `QwenAudioVenvReady bool`, `QwenAudioPackages string`, `QwenAudioProvider string`, `QwenAudioProviderMismatch bool`
  - `(s *Service) MLXAudioPythonPath() string`, `(s *Service) QwenAudioPythonPath() string`
  - `env.BuildMLXAudioVenvCmds(uvPath, venvDir, pypiMirror, pythonInstallMirror string, baseEnv []string) []task.ProcessSpec`
  - `env.BuildQwenAudioVenvCmds(goos, uvPath, venvDir, provider, cudaVersion, pypiMirror, pythonInstallMirror, overrideIndexURL string, baseEnv []string) []task.ProcessSpec`
  - `env.WriteQwenAudioOverridesFile(path string) error`（写入 `transformers==4.57.6\n`）
  - `env.WriteQwenTorchConstraintsFile(path, torchVersion, torchaudioVersion string) error`（同时锁定 `torch==<ver>` 与 `torchaudio==<ver>`）
  - `(s *Service) EnsureMLXAudioVenv(ctx context.Context, pypiMirror string, onLog func(string)) error`
  - `(s *Service) EnsureQwenAudioVenv(ctx context.Context, pypiMirror string, onLog func(string)) error`

- [ ] **Step 1: 编写失败的单元测试**

  - `internal/config/paths_platform_test.go`：断言 macOS 与 Windows 下 `PathsForPlatform` 返回正确的 `MLXAudioVenvDir` 与 `QwenAudioVenvDir`，且 `EnsureDirs` 不预创建这两个目录。
  - `internal/env/media_env_test.go`：
    - `TestBuildMLXAudioVenvCmds`：校验安装 `mlx-audio`、`soundfile`、`av`，且尊重 `tsinghua` 镜像。
    - `TestBuildQwenAudioVenvCmds`:
      - Windows `cuda`（`12.6`）：Step 0 `uv venv --python 3.12`；Step 1 使用 `TorchIndexCUDA126` 同时安装 `torch` 和 `torchaudio`；Step 2 带 `-c <venv>/torch_constraints.txt` 和 `--override <venv>/overrides.txt` 安装 `qwen-asr`、`qwen-tts`、`av`。
      - Windows `cpu`：Step 1 使用 `TorchIndexCPU` 安装 `torch` 和 `torchaudio`；Step 2 带 `-c` 与 `--override` 安装 `qwen-asr`、`qwen-tts`、`av`。
      - macOS：Step 1 安装 `torch`、`torchaudio`（跟随 `pypiMirror`）；Step 2 带 `-c` 与 `--override` 安装 `qwen-asr`、`qwen-tts`、`av`。
    - `TestEnsureQwenAudioVenvSwitchesProviderEvenWhenPythonExists`：模拟已存在 `python.exe` 且旧 `provider_state.json` 为 `cpu`，当 `detectGPUsFn` 返回 NVIDIA GPU 时，校验仍然执行 Step 1（CUDA `torch`+`torchaudio`）与 Step 2 并更新 `provider_state.json` 为 `"cuda"`。
    - `TestQwenAudioOverridesAndConstraints`：断言 `overrides.txt` 为 `transformers==4.57.6\n`，`torch_constraints.txt` 同时包含 `torch==...` 和 `torchaudio==...`，拒绝非法版本字符串。
    - `TestQwenAudioProviderMismatchDetection`：测试 `provider_state.json` 为 `cpu` 而当前有 NVIDIA GPU（及反之）时 `computeQwenAudioMismatch` 返回 `true`；一致时返回 `false`。
    - `TestEnsureMLXAudioVenvRejectsWindows`：Windows 下调用 `EnsureMLXAudioVenv` 直接返回中文错误。

- [ ] **Step 2: 运行测试确认失败**

  Run: `go test -v ./internal/config -run TestPaths && go test -v ./internal/env -run "TestBuildMLXAudio|TestBuildQwenAudio|TestEnsureQwenAudio|TestQwenAudio|TestEnsureMLXAudio"`
  Expected: FAIL（字段和函数未定义）。

- [ ] **Step 3: 实现路径、命令构建、安装与轻量探测**

  - `internal/config/paths.go` 增加字段与 `PathsForPlatform` 赋值，不加入 `EnsureDirs`。
  - `internal/env/env.go`：扩展 `Status` 与 `Service` 互斥锁；`Detect()` 在 macOS 调 `probeMLXAudioVenv`，双端调 `probeQwenAudioVenv`（读取 `provider_state.json` 计算 `QwenAudioProvider` 与 `QwenAudioProviderMismatch`，绝不启动时 `import torch`）。
  - `internal/env/media_env.go`：
    - 复用 `internal/env/torch_install.go` 的 `ResolveTorchIndexURL`、`buildTorchUVEnv`、`writeFileAtomic`、`reTorchVersion`、`readProviderState`（新增兼容 `cuda_available` 字段或在 `providerState` 中可选读取）。
    - `EnsureQwenAudioVenv`：Windows 下通过 `s.detectGPUsFn(ctx)` 判定是否有 NVIDIA GPU → `cuda`（提取 `CUDAVersion`）否则 `cpu`；磁盘预检（`cuda` ≥ 8 GiB，`cpu` ≥ 4 GiB）；当 venv 不存在或 `installedProvider != targetProvider` 时执行完整 Step 0/1（或已存在 venv 则仅执行 Step 1 + Step 2 重装覆盖，确保切换 CUDA/CPU 不跳过 Step 1）；探测 `torch` 与 `torchaudio` 分发包版本和 `torch.cuda.is_available()`（仅在安装末尾执行一次！）写入 `torch_constraints.txt` 与 `provider_state.json`；原子写出 `overrides.txt` 后执行 Step 2；Windows 若检测到 `provider == "cuda"` 但 `torch.cuda.is_available()` 为 `false` 则给出明确中文告警或记录 `cuda_available: false`。
    - `probeMLXAudioVenv`：调 `qwen_audio_helper.py probe --backend mlx`（若脚本不存在则走轻量 `-c` `importlib.metadata`）。
    - `probeQwenAudioVenv`：调 `qwen_audio_helper.py probe --backend torch` 并读 `provider_state.json`。

- [ ] **Step 4: 运行测试确认通过**

  Run: `go test -timeout 60s ./internal/config ./internal/env`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add internal/config/paths.go internal/config/paths_platform_test.go internal/env/env.go internal/env/media_env.go internal/env/media_env_test.go
  git commit -m "feat(env): add isolated mlx-audio-venv and qwen-audio-venv with Windows CUDA support"
  ```

---

### Task 3: 新增 `python/qwen_audio_helper.py` 及其桩测试

**Files:**
- Create: `python/qwen_audio_helper.py`
- Create: `python/test_qwen_audio_helper.py`

**Interfaces:**
- Produces CLI（`python/embed.go` 通过 `//go:embed *.py` 自动打包）：
  - `probe --backend mlx|torch` → `{"event":"probe","backend":"mlx"|"torch",...}`
  - `asr --backend mlx|torch --model-dir <dir> --audio <path> --language <str> --device <auto|cpu|cuda|mps>` → 流式 `progress` / `warning` / `segment` 与最终 `{"event":"done","text":"...","language":"...","duration_sec":0.0,"device_used":"...","has_timestamps":true|false,"segments":[...]}`
  - `tts --backend mlx|torch --model-dir <dir> --text <str> --output <wav_path> --language <str> --variant <custom_voice|voice_design|base> [--speaker <str>] [--instruct <str>] [--ref-audio <path>] [--ref-text <str>] [--device <auto|cpu|cuda|mps>]` → `progress` / `warning` 与最终 `{"event":"done","output_path":"...","sample_rate":24000,"duration_sec":0.0,"samples":0,"device_used":"..."}`
  - 错误统一输出 `{"event":"error","message":"中文可读错误"}` 并以非 0 退出码退出；第三方输出重定向至 `sys.stderr`。

- [ ] **Step 1: 编写失败的 Python 桩测试 `python/test_qwen_audio_helper.py`**

  覆盖用例：
  - `test_probe_mlx_and_torch`: 仅调用 `importlib.metadata` / `find_spec`（mock），不导入 `torch` / `mlx_audio`。
  - `test_decode_audio_to_temp_wav_cleans_up_on_error`: 使用 mock `av` 模块验证非 WAV 输入会被解码成临时 `.wav`，且当回调/推理抛出 `RuntimeError` 时临时 `.wav` 一定被删除。
  - `test_asr_mlx_with_and_without_segments`: 桩 `mlx_audio.stt.load`：有 `segments` 时逐条 emit `segment` 且 `has_timestamps=True`；只有 `text` 时 `has_timestamps=False`。
  - `test_asr_torch_cuda_and_mps_fallback`: `device="auto"` 下 CUDA 不可用或 MPS 抛异常时自动回退 `cpu` 并 emit `warning`，`device_used="cpu"`。
  - `test_tts_custom_voice_voice_design_base`:
    - `custom_voice` 缺 `speaker` 报错；`voice_design` 缺 `instruct` 报错；`base` 缺 `ref_audio` 或超 50 MiB 或扩展名非法报错。
    - `base` 传入空 `ref_text` 时：`torch` 分支传 `x_vector_only_mode=True` 并 emit `warning`；`mlx` 分支正常调用并若遇不支持空 `ref_text` 的异常则转中文提示。
    - `soundfile.write` 抛异常时清理半成品输出 `.wav`。
  - `test_sox_missing_error_translated`: 模拟 Windows 缺少 `sox` 可执行文件的异常消息，输出包含中文排查建议。

- [ ] **Step 2: 运行测试确认失败**

  Run: `python3 -m unittest python/test_qwen_audio_helper.py -v`
  Expected: FAIL（`ModuleNotFoundError: No module named 'qwen_audio_helper'`）。

- [ ] **Step 3: 实现 `python/qwen_audio_helper.py`**

  - 结构对齐 `python/asr_helper.py` 与 `python/tts_helper.py`（`_REAL_STDOUT`、`emit`、`fail`、`_JsonArgumentParser`、环境变量 `HF_HUB_DISABLE_TELEMETRY=1`、`HF_HUB_DISABLE_XET=1`、`NO_COLOR=1`、macOS `PYTORCH_ENABLE_MPS_FALLBACK=1`）。
  - 预解码上下文管理器 `prepared_audio_wav(path, target_sr=16000)`：若非 16-bit PCM WAV（或扩展名不为 `.wav`），使用 `av.open` + `AudioResampler(format="s16", layout="mono", rate=target_sr)` 写入 `tempfile.mkstemp(prefix="tunedesk-audio-", suffix=".wav")` 并在 `finally` 删除；纯合法 WAV 且采样率匹配时也可直接复用（或无 `av` 时仅允许标准 `.wav`/`.flac` 并对其他格式给出中文提示要求修复环境安装 `av`）。
  - 严格校验 `--model-dir` 存在且包含 `config.json`；音频 `0 < size <= 500 MiB`（`ref_audio` `<= 50 MiB`）；文本 `1..5000` 字符。
  - 捕获 `sox` 缺失异常并翻译为可读中文错误。
  - `mlx` 与 `torch` 分支分别通过可注入参数（便于单测桩替换）实现 `run_asr` / `run_tts`。

- [ ] **Step 4: 运行测试确认通过**

  Run: `python3 -m unittest python/test_qwen_audio_helper.py python/test_media_helpers.py -v`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add python/qwen_audio_helper.py python/test_qwen_audio_helper.py
  git commit -m "feat(python): add qwen_audio_helper.py with av pre-decoding and mlx/torch backends"
  ```

---

### Task 4: Go `internal/media` 路由、校验与结果扩展

**Files:**
- Modify: `internal/media/service.go`
- Modify: `internal/media/asr.go`
- Modify: `internal/media/tts.go`
- Test: `internal/media/service_test.go`

**Interfaces:**
- Consumes: `env.Service.MLXAudioPythonPath()`, `env.Service.QwenAudioPythonPath()`, `python/qwen_audio_helper.py`
- Produces:
  - `media.ModelRef{ID, RepoID, LocalPath, ModelType, Format, Capability, TTSModelType string}`
  - `(s *Service) SetModelLookup(fn func(modelID string) (ModelRef, error))`
  - `media.ASRRequest` 新增：`Engine string`（`engine,omitempty`）, `ModelID string`（`model_id,omitempty`）
  - `media.ASRResult` 新增：`HasTimestamps bool`（`has_timestamps`）
  - `media.TTSRequest` 新增：`Engine string`（`engine,omitempty`）, `ModelID string`（`model_id,omitempty`）, `Instruct string`（`instruct,omitempty`）, `RefAudioPath string`（`ref_audio_path,omitempty`）, `RefText string`（`ref_text,omitempty`）, `Device string`（`device,omitempty`）
  - `media.TTSResult` 新增：`DeviceUsed string`（`device_used,omitempty`）, `Warning string`（`warning,omitempty`）

- [ ] **Step 1: 编写失败的单元测试**

  在 `internal/media/service_test.go` 新增用例：
  - `TestASRQwenRoutingAndValidation`:
    - `engine=""` / `"faster-whisper"` 保持原有 `asr_helper.py` 参数与 `HasTimestamps == true`。
    - `engine="qwen3-asr"` + `mlx` 模型（macOS）→ 调 `mlxAudioPythonPath` + `qwen_audio_helper.py asr --backend=mlx --model-dir=<local_path>`，且环境含 `HF_HUB_OFFLINE=1`。
    - `engine="qwen3-asr"` + `hf` 模型（macOS / Windows）→ 调 `qwenAudioPythonPath` + `--backend=torch`。
    - `engine="qwen3-asr"` + `mlx` 模型（Windows）→ 直接返回中文错误且不启动子进程。
    - `model_id` 不存在、目录不存在或 `capability != "asr"` → 拦截并返回中文错误。
    - 脚本返回 `has_timestamps: false` → `ASRResult.HasTimestamps == false` 且 `SRT == ""`。
  - `TestTTSQwenRoutingAndValidation`:
    - `engine="kokoro"` 行为零回归。
    - `engine="qwen3-tts"` 不要求 `espeak-ng`。
    - `custom_voice` 缺 `Voice` 报错；`voice_design` 缺 `Instruct` 报错；`base` 校验 `RefAudioPath` 扩展名与 `<= 50 MiB` 上限，允许 `RefText` 为空。
    - 子进程 emit `{"event":"warning","message":"..."}` 与 `done`（含 `device_used`）→ 写入 `TTSResult.Warning` 与 `TTSResult.DeviceUsed`。
    - 取消上下文时清理半成品 `.wav` 并返回 `context.Canceled`。

- [ ] **Step 2: 运行测试确认失败**

  Run: `go test -v ./internal/media -run "TestASRQwen|TestTTSQwen"`
  Expected: FAIL（字段和方法未定义）。

- [ ] **Step 3: 实现 `internal/media` 路由与参数校验**

  - `service.go`：定义 `ModelRef`、`SetModelLookup`、`goos` 钩子（默认 `runtime.GOOS`）、`mlxAudioPythonFn`、`qwenAudioPythonFn`、`resolveQwenAudioRuntime(ref ModelRef, capability string) (pythonPath, backend, helperScript string, err error)`、`buildQwenOfflineEnv()`（在 `s.buildEnv()` 基础上覆盖 `HF_HUB_OFFLINE=1`）。
  - `asr.go`：`Transcribe` 按 `req.Engine` 分流；`qwen3-asr` 分支校验 `ModelID`、路由运行时、透传 `has_timestamps`（仅当 `has_timestamps` 为 `true` 时生成 `SRT`）；`faster-whisper` 分支设 `result.HasTimestamps = true`。
  - `tts.go`：`Synthesize` 按 `req.Engine` 分流；`qwen3-tts` 分支校验 `ref.TTSModelType` 必须为 `custom_voice` / `voice_design` / `base` 之一（为空或未知时返回 `errorsx.New("invalid_tts_input", ...)`），并按对应变体校验参数，收集 `warning` 行合并到 `TTSResult.Warning`（去重/换行连接）与 `DeviceUsed`。

- [ ] **Step 4: 运行测试确认通过**

  Run: `go test -timeout 60s ./internal/media`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add internal/media/service.go internal/media/asr.go internal/media/tts.go internal/media/service_test.go
  git commit -m "feat(media): route qwen3-asr and qwen3-tts local models with strict validation"
  ```

---

### Task 5: Wails 绑定、DTO 与 Pinia Stores 接线

**Files:**
- Modify: `app.go:280-350,712-762`
- Modify: `frontend/wailsjs/go/main/App.js`, `frontend/wailsjs/go/main/App.d.ts`, `frontend/wailsjs/go/models.ts`
- Modify: `frontend/src/lib/wails.ts`
- Modify: `frontend/src/stores/env.ts`
- Modify: `frontend/src/stores/models.ts`
- Modify: `frontend/src/stores/voice.ts`

**Interfaces:**
- Consumes: Task 1 `model.InspectModelCapability`, Task 2 `env.EnsureMLXAudioVenv` / `EnsureQwenAudioVenv`, Task 4 `media.SetModelLookup`
- Produces:
  - `App.EnvInstallMLXAudio(pypiMirror string) error`
  - `App.EnvInstallQwenAudio(pypiMirror string) error`
  - `useEnvStore()`: `mlxAudioReady`, `mlxAudioVersion`, `qwenAudioReady`, `qwenAudioPackages`, `qwenAudioProvider`, `qwenAudioProviderMismatch`, `installingMLXAudio`, `installingQwenAudio`, `installMLXAudio(pypiMirror)`, `installQwenAudio(pypiMirror)`
  - `useModelsStore()`: `chatModels`（`llm` 或 `vlm`）, `asrModels`（`asr`）, `ttsModels`（`tts`）
  - `useVoiceStore()`: `asrHasTimestamps`, `ttsWarning`, 扩展 `transcribe(opts)` / `synthesize(opts)`（保留位置参数兼容或统一对象参数，并更新 `VoiceView.vue` 调用）

- [ ] **Step 1: 更新 `app.go` 注入 `SetModelLookup` 并新增环境安装绑定**

  - 在 `app.go` `startup`（`mediaSvc := media.NewService(...)` 后）注入 `mediaSvc.SetModelLookup(...)`，直接从 SQLite `models` 表查询 `id, repo_id, local_path, model_type`，再调用 `model.DetectModelFormat` 与 `model.InspectModelCapability` 构造 `media.ModelRef`。
  - 新增 `EnvInstallMLXAudio(pypiMirror string) error` 与 `EnvInstallQwenAudio(pypiMirror string) error`（沿用 `a.beginOp()` 与 `rpcError(...)`）。

- [ ] **Step 2: 同步更新 Wails 绑定与 `frontend/src/lib/wails.ts`**

  - 优先运行 `wails generate module`；若当前环境未安装 `wails` CLI，则手工精确对齐 `frontend/wailsjs/go/main/App.{js,d.ts}` 与 `frontend/wailsjs/go/models.ts` 中新增的方法与字段。
  - 在 `frontend/src/lib/wails.ts` 导出 `wailsApi.env.installMLXAudio` / `wailsApi.env.installQwenAudio`。

- [ ] **Step 3: 更新 `env.ts`、`models.ts`、`voice.ts`**

  - `models.ts`：定义 `chatModels`（`!m.capability || m.capability === 'llm' || m.capability === 'vlm'`）、`asrModels`（`m.capability === 'asr'`）、`ttsModels`（`m.capability === 'tts'`）。
  - `env.ts`：新增状态与安装方法。
  - `voice.ts`：支持传 `ASRRequest` / `TTSRequest` 全字段，记录 `asrHasTimestamps` 与 `ttsWarning`。

- [ ] **Step 4: 验证后端测试与前端类型检查**

  Run: `go test -timeout 60s . && npm --prefix frontend run type-check`
  Expected: `go test` PASS；`type-check` 仅剩待 Task 6 更新的视图错误（如有）或 PASS。

- [ ] **Step 5: Commit**

  ```bash
  git add app.go frontend/wailsjs frontend/src/lib/wails.ts frontend/src/stores/env.ts frontend/src/stores/models.ts frontend/src/stores/voice.ts
  git commit -m "feat(bindings): wire Qwen audio env installers, model lookup, and Pinia stores"
  ```

---

### Task 6: 前端界面适配（VoiceView / ModelsView / SettingsView / 5 个过滤视图）

**Files:**
- Modify: `frontend/src/views/VoiceView.vue`
- Modify: `frontend/src/views/ModelsView.vue:492-583,645-656`
- Modify: `frontend/src/views/SettingsView.vue:715-835`
- Modify: `frontend/src/views/ApiChatView.vue:125-131,245-251,610-616`
- Modify: `frontend/src/views/TrainView.vue:362-368,680-686`
- Modify: `frontend/src/views/ExportView.vue:174-180,361-367`
- Modify: `frontend/src/views/AdaptersView.vue:234-239,286-291,441-446,793-799,920-926,958-964`
- Modify: `frontend/src/views/DatasetsView.vue:182-188,745-751`

- [ ] **Step 1: 更新 `VoiceView.vue`**

  - ASR Tab：
    - 新增「识别引擎」切换：`faster-whisper（内置规格）` / `Qwen3-ASR（本地模型）`（默认 `faster-whisper`）。
    - 切到 `Qwen3-ASR` 时展示 `modelsStore.asrModels` 下拉（空则提供跳去「模型库」的按钮）；按 `format` 决定需检查 `mlxAudioReady` 还是 `qwenAudioReady`（Windows 选 `mlx` 给出清晰错误提示，不显示安装按钮）；`qwenAudioProviderMismatch` 时显示一键重装切换横幅；`mlx` 格式固定显示 `Apple Silicon (Metal)` 隐藏设备下拉，`hf` 格式默认 `auto` 并去掉 Whisper 专用 `int8` 文案。
    - 结果区：当 `voiceStore.asrResult && voiceStore.asrResult.has_timestamps === false` 时禁用「导出 SRT」并加中文 tooltip；无时间戳分段不显示误导性的 `00:00 - 00:00`。
  - TTS Tab：
    - 新增「合成引擎」切换：`Kokoro（中英轻量）` / `Qwen3-TTS（本地模型）`（默认 `Kokoro`）。
    - 切到 `Qwen3-TTS` 时**隐藏** `espeak-ng` 告警横幅与依赖拦截；隐藏 Kokoro 语速滑块；展示 `modelsStore.ttsModels` 下拉与环境安装/重装横幅；`hf` 格式提供设备下拉（默认 `auto` / `cpu`），`mlx` 固定 Metal。
    - 按所选模型的 `tts_model_type` 动态渲染：
      - `custom_voice`：语言 + 音色（优先 `m.tts_speakers`，空则提供常见内置建议并支持手输）+ 可选 `instruct`。
      - `voice_design`：语言 + 必填 `instruct` 文本框。
      - `base`：语言 + 必填参考音频文件选择器（复用 `pickAudioFile`）+ **选填** `ref_text`（附提示：“填写参考音频逐字稿效果更好；留空将使用仅音色向量模式”）。
    - 若 `voiceStore.ttsResult?.warning` 非空，在试听面板展示 `banner-warn` 提示。

- [ ] **Step 2: 更新 `ModelsView.vue` 与 `SettingsView.vue`**

  - `ModelsView.vue`：在「架构 / 精度」列增加能力标签（`LLM`、`VLM 识图`、`ASR 语音识别`、`TTS 语音合成` + TTS 变体 `CustomVoice`/`VoiceDesign`/`Base`）；修正第 651 行提示文案为 `按下载量排序；支持语言模型微调/对话、VLM 识图对话，以及已适配的 Qwen3-ASR / Qwen3-TTS 本地语音推理`；对 `asr` / `tts` 禁用「用于训练」与「导出」按钮并加提示。
  - `SettingsView.vue`：新增「Qwen 语音环境」卡片：macOS 展示 `mlx-audio-venv`（主力，Metal）与 `qwen-audio-venv`（可选，官方 `Qwen/*` 权重）；Windows 展示 `qwen-audio-venv`（带 `CUDA`/`CPU` 标签及不匹配时「切换重装」按钮）。

- [ ] **Step 3: 统一 5 个非语音视图改用 `modelsStore.chatModels`**

  - 将 `ApiChatView.vue`、`TrainView.vue`、`ExportView.vue`、`AdaptersView.vue`、`DatasetsView.vue` 中的下拉列表与 `[0]` 默认自动选中统一替换为 `modelsStore.chatModels`（保留 `TrainView.vue:115,313` 与 `ExportView.vue:294` 等按 ID 查历史记录显示名称的 `localModels.find(...)` 不动）。
  - `ApiChatView.vue` 下拉项对 `m.capability === 'vlm'` 追加 `（识图）` 标识。

- [ ] **Step 4: 运行前端类型检查与构建**

  Run: `npm --prefix frontend run type-check && npm --prefix frontend run build`
  Expected: 零报错通过。

- [ ] **Step 5: Commit**

  ```bash
  git add frontend/src/views/VoiceView.vue frontend/src/views/ModelsView.vue frontend/src/views/SettingsView.vue frontend/src/views/ApiChatView.vue frontend/src/views/TrainView.vue frontend/src/views/ExportView.vue frontend/src/views/AdaptersView.vue frontend/src/views/DatasetsView.vue
  git commit -m "feat(ui): integrate local Qwen3-ASR/TTS controls, capability badges, and chatModels filtering"
  ```

---

### Task 7: 全量回归验证与本地冒烟核对

**Files:**
- 无预期源码改动（若测试发现问题按根因修复并补提交）。

- [ ] **Step 1: 运行 Python 单元测试**

  Run: `python3 -m unittest python/test_qwen_audio_helper.py python/test_media_helpers.py python/test_vlm_helpers.py -v`
  Expected: PASS

- [ ] **Step 2: 运行 Go 全量测试**

  Run: `go test -timeout 60s ./...`
  Expected: PASS（若出现既有历史竞态如 `windows_server_test.go`，单独核实并如实说明）。

- [ ] **Step 3: 运行前端类型检查与生产构建**

  Run: `npm --prefix frontend run type-check && npm --prefix frontend run build`
  Expected: PASS

- [ ] **Step 4: 检查本地变更范围与工作区干净状态**

  Run: `git status && git log -n 8 --oneline`
  Expected: 所有任务已按序提交且无意外未追踪文件。

- [ ] **Step 5: 真机冒烟（按本机环境可用性执行）**

  若本机已安装 `mlx-audio-venv` 或 `qwen-audio-venv` 且本地缓存已有 `Qwen3-ASR` / `Qwen3-TTS` 模型，实测各跑通一次转写/合成并核对 `config.json` 字段兼容性（尤其是 `mlx-community/Qwen3-*` 的 `model_type` / `tts_model_type` / `talker_config.spk_id`）；若尚未安装环境或未在应用目录找到模型，如实报告“需在应用内一键安装 `mlx-audio-venv`/`qwen-audio-venv` 后做真机实测”。
