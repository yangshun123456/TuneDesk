# TuneDesk 实时麦克风流式转写（边说话边出字）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 TuneDesk 的「语音工具 → 语音转文字（ASR）」新增实时麦克风流式转写（边说话边出字），同时支持 `faster-whisper` 与 `Qwen3-ASR` 双引擎，且零新增音频依赖、不新开 HTTP/WebSocket 端口。

**Architecture:** 前端通过 Wails v2 `WKWebView` / `WebView2` 原生 `getUserMedia` + Web Audio（`AudioWorkletNode` 优先，失败回退 `ScriptProcessorNode`）采集并重采样为 16kHz 单声道 Int16 PCM 分片，经 Wails RPC 推送给 Go 控制面；Go 扩展 `task.ProcessSpec.OnStdin`（内部 `os.Pipe()` 并在 `cmd.Start()` 后立即关闭父进程侧 `stdinR`，彻底避免 `io.Pipe` + `cmd.Wait()` 死锁），拉起常驻 Python ASR 子进程（`asr_helper.py stream` / `qwen_audio_helper.py stream`），复用纯标准库 `python/asr_stream_core.py` 完成能量 VAD、单槽合并 `partial` 草稿与有界 `finalize_queue` 定稿。

**Tech Stack:** Go 1.24 / Wails v2.17.1、Python 3（纯标准库 `wave` / `threading` / `collections` / `array` / `base64` / `json`）、Vue 3 + TypeScript + Pinia（无新增 npm / Python / C 依赖）。

**Spec:** [docs/superpowers/specs/2026-12-28-realtime-mic-asr-design.md](../specs/2026-12-28-realtime-mic-asr-design.md)（macOS `wails://wails/` 真机冒烟实测已通过：`isSecureContext: true`，`hasAudioWorklet: true`，`getUserMediaTest: "ok"`，`tracks: 1`）。

## Global Constraints

- **零新增依赖**：不得引入 `sounddevice` / `pyaudio` / `portaudio` / 新 npm 包；`python/asr_stream_core.py` 必须纯标准库实现（自动由 `python/embed.go` `//go:embed *.py` 打包同步）。
- **零新端口**：不得新开 HTTP / WebSocket 端口，仅通过 Wails RPC + `media:asr_event` + 子进程 `stdin/stdout` JSONL 通信。
- **不落盘录音**：实时麦克风原始音频不得持久化落盘；单句临时 `.wav` 在推理完成或异常后必须于 `finally` 删除。
- **单槽背压**：`partial` 推理必须采用单槽合并覆盖（`latest_partial`），严禁将草稿排队；`finalize_queue` 上限 `8` 句。
- **共享并发槽与零回归**：实时流与文件转写共享 `s.asrActive` / `s.asrCancel`（上限 1）；`ASRTranscribe`、`asr_helper.py transcribe`、`qwen_audio_helper.py asr` 接口与行为零改动；不得修改当前已重构为纯 `Qwen3-TTS` 的 TTS 逻辑与 `internal/model/scanner.go`。
- **帧上限校验**：单帧 base64 解码上限 `128 * 1024` 字节（128 KiB）、非空、偶数字节、`sample_rate == 16000`。
- **VAD 与节流默认值**：`rms_threshold = 0.012`、`min_speech_ms = 250`、`silence_finalize_ms = 900`、`max_utterance_s = 15.0`、`preroll_ms = 250`、`partial_interval_ms = 800`（`faster-whisper`）/ `1200`（`qwen3-asr`）、停止排空宽限 `30s`。
- **工作区隔离提示**：若工作区尚存未提交的 TTS 重构改动，提交本计划任务时仅 `git add` 各任务列出的文件，勿混入无关改动。
- **macOS 调试提醒**：真机验证麦克风权限须通过 `open` / 双击启动 `.app`，不可直接执行 `Contents/MacOS/` 内部二进制（否则会继承父进程 TCC 上下文导致 `NotAllowedError`）。

## Review Focus

1. **`stopping` 阶段迟到音频帧或重复 `StopASRStream()`**：向已关闭 `stdinW` 写入绝不能 panic 或死锁，第二次 `StopASRStream()` 必须安全返回错误或幂等结束，不重复触发 `cancel()`（覆盖在 Task 5 `asr_stream_test.go`）。
2. **`partial` 或单句推理抛错时的清理与恢复**：单句 `transcribe_fn` 失败时不得遗留临时 `.wav`，且 `partial` 非致命异常不应使会话静默挂死（覆盖在 Task 3/4 `test_asr_stream.py`）。
3. **非 16kHz 麦克风采样率重采样与尾帧 flush**：如 48kHz / 44.1kHz 输入分片跨块拼接、线性重采样至 16kHz、Int16 削波限幅与 `flush()` 尾音输出不得丢帧或产生奇数字节（覆盖在 Task 7 `micAudioMath.test.ts`）。
4. **`loading` 阶段用户立即点击停止或切换离开 `VoiceView`（`onUnmounted`）**：必须中止等待 `ready`、关闭麦克风轨与子进程、恢复 `'idle'` 状态且不弹出错误卡片（覆盖在 Task 8 类型与逻辑设计 + `stopASRStream` 取消路径测试，以及 Task 5 `StopASR` 在 `ready` 前取消测试）。
5. **子进程崩溃退出期间调用 `PushASRStreamChunk` 与重启会话**：必须立即得到 broken pipe / 未活跃错误而非死锁，`s.asrActive` 回收后可立即启动下一轮流会话（覆盖在 Task 2 `process_test.go` 与 Task 5 `asr_stream_test.go`）。

---

### Task 1: macOS 麦克风权限与 Hardened Runtime 签名配置

**Files:**
- Modify: `build/darwin/Info.plist`
- Create: `build/darwin/Info.dev.plist`
- Create: `build/darwin/entitlements.plist`
- Modify: `scripts/package-dmg.sh:109-113`

**Interfaces:**
- Produces: macOS 正式包与 `wails dev` 包的 `NSMicrophoneUsageDescription`，以及 Developer ID Hardened Runtime 签名挂载的 `com.apple.security.device.audio-input = true`。

- [ ] **Step 1: 在 `build/darwin/Info.plist` 末尾 `</dict>` 前新增 `NSMicrophoneUsageDescription`**
  - 文案固定：`TuneDesk 需要使用麦克风进行本地实时语音转文字，音频仅在本机处理。`
- [ ] **Step 2: 创建 `build/darwin/Info.dev.plist`**
  - 基于 Wails v2.17.1 内置 `Info.dev.plist` 模板，保留 `NSAppTransportSecurity.NSAllowsLocalNetworking = true`，`LSMinimumSystemVersion` 设为 `13.5`，并写入相同的 `NSMicrophoneUsageDescription`。
- [ ] **Step 3: 创建 `build/darwin/entitlements.plist`**
  - 仅声明 `<key>com.apple.security.device.audio-input</key><true/>`，不添加多余权限。
- [ ] **Step 4: 更新 `scripts/package-dmg.sh` Developer ID 签名分支**
  - 仅对 `${APP_BUNDLE}` 追加 `--entitlements "${ROOT_DIR}/build/darwin/entitlements.plist"`；`${RESOURCES_DIR}/bin/uv` 不挂载该 entitlement；若文件不存在直接退出报错。
- [ ] **Step 5: 验证 plist 与 shell 语法**
  - Run: `plutil -lint build/darwin/Info.plist build/darwin/Info.dev.plist build/darwin/entitlements.plist && bash -n scripts/package-dmg.sh`
  - Expected: 全部输出 `OK` 且 `bash -n` 退出码 0。
- [ ] **Step 6: Commit**
  - `git add build/darwin/Info.plist build/darwin/Info.dev.plist build/darwin/entitlements.plist scripts/package-dmg.sh`
  - `git commit -m "build(darwin): add microphone usage description and audio-input entitlement"`

---

### Task 2: Go `task.ProcessSpec.OnStdin` 无死锁管道扩展

**Files:**
- Modify: `internal/task/process.go:22-132`
- Create: `internal/task/process_test.go`

**Interfaces:**
- Produces: `ProcessSpec.OnStdin func(stdin io.WriteCloser)`（`RunProcess` 在 `OnStdin != nil` 时内部创建 `os.Pipe()`，将 `cmd.Stdin = stdinR`，在 `cmd.Start()` 失败时关闭两端且不回调，在 `onWait` 中立即关闭父进程侧 `stdinR` 后调用 `spec.OnStdin(stdinW)`）。
- Consumes: 无（保持现有 `runOSProcess` Unix/Windows 签名零改动）。

- [ ] **Step 1: 编写失败测试 `internal/task/process_test.go`**
  - 使用跨平台 `go test` 辅助子进程模式（`os.Args[0]` + `-test.run=TestHelperStdinProcess`）验证：
    1. `TestRunProcessOnStdinEchoAndEOF`：通过 `stdinW` 写入一行并关闭后，子进程从 stdin 读回并输出到 stdout，返回 `nil`。
    2. `TestRunProcessOnStdinStartFailureSkipsCallback`：无效命令路径触发 `cmd.Start()` 失败时，`OnStdin` 不被调用且返回错误。
    3. `TestRunProcessOnStdinChildExitDoesNotDeadlock`：子进程忽略 stdin 立即 `os.Exit(0)`，父进程**故意不关闭 `stdinW`**，断言 `RunProcess` 在 `2s` 内正常返回，随后对 `stdinW` 的写入立即返回错误（覆盖 Review Focus #5）。
    4. `TestRunProcessOnStdinCancelTerminates`：子进程阻塞读 stdin，取消 `ctx` 后在 `3s` 内返回 `context.Canceled` 且关闭管道不泄漏。
- [ ] **Step 2: 运行测试确认编译/断言失败**
  - Run: `go test -v ./internal/task -run TestRunProcessOnStdin`
  - Expected: FAIL（`unknown field OnStdin in struct literal of type ProcessSpec`）。
- [ ] **Step 3: 在 `internal/task/process.go` 实现 `OnStdin`**
  - `ProcessSpec` 增加 `OnStdin func(stdin io.WriteCloser)`。
  - 若 `spec.OnStdin != nil`，用 `os.Pipe()` 创建 `(stdinR, stdinW)` 并赋值 `cmd.Stdin = stdinR`；`defer` 仅在 `handedOff == false` 时关闭 `stdinW`（保证移交后由调用方掌控写端生命周期，避免双重关闭或并发竞争）；`onWait()` 中先关闭 `stdinR` 再置 `handedOff = true` 并调用 `spec.OnStdin(stdinW)`。
- [ ] **Step 4: 运行测试验证通过**
  - Run: `go test -v -race ./internal/task`
  - Expected: PASS（含新增 4 个用例及既有进程组清理测试）。
- [ ] **Step 5: Commit**
  - `git add internal/task/process.go internal/task/process_test.go`
  - `git commit -m "feat(task): add deadlock-free OnStdin pipe hook to RunProcess"`

---

### Task 3: 纯标准库流式 VAD 与背压调度器 `python/asr_stream_core.py`

**Files:**
- Create: `python/asr_stream_core.py`
- Create: `python/test_asr_stream.py`

**Interfaces:**
- Produces:
  - 常量：`SAMPLE_RATE = 16000`、`MAX_PCM_CHUNK_BYTES = 128 * 1024`、`MAX_FINALIZE_QUEUE = 8`、`DEFAULT_RMS_THRESHOLD = 0.012`、`DEFAULT_MIN_SPEECH_MS = 250`、`DEFAULT_SILENCE_FINALIZE_MS = 900`、`DEFAULT_MAX_UTTERANCE_S = 15.0`、`DEFAULT_PREROLL_MS = 250`。
  - `calc_pcm16_rms(pcm_bytes: bytes) -> float`：计算小端 s16le 单声道归一化 RMS（`0.0..1.0`），空输入返回 `0.0`。
  - `write_pcm16_wav(pcm_bytes: bytes, sample_rate: int = 16000)`：上下文管理器，用标准库 `wave` 写临时 `.wav` 并于 `finally` 安全删除（即使异常也删）。
  - `run_stream_loop(stdin_iter, transcribe_fn, emit_fn, *, device_used: str = "cpu", partial_interval_ms: int = 800, rms_threshold: float = 0.012, min_speech_ms: int = 250, silence_finalize_ms: int = 900, max_utterance_s: float = 15.0, preroll_ms: int = 250, max_finalize_queue: int = 8) -> dict`：
    - `transcribe_fn(pcm_bytes: bytes) -> tuple[str, str]` 返回 `(text, detected_lang)`。
    - 协议事件：`partial`、`segment`、`warning`、`done`（含 `has_timestamps: True`、`segments`、`text`、`language`、`duration_sec`、`device_used`）；调用方先发 `ready` 再进入 `run_stream_loop`。
    - 读取线程 + 推理线程：单槽合并 `latest_partial`、`finalize_queue` 优先于 `partial`、队列满丢弃最旧并节流 emit `warning`、`stop` 或 EOF 冲洗 `>= min_speech_ms` 尾句。
    - 非法帧（非 JSON、`sample_rate != 16000`、奇数字节、`> 128 KiB`、非法 base64）emit `warning` 并丢弃当前帧，绝不崩溃。
    - `partial` 推理抛异常时 emit 节流 `warning` 并继续会话；定稿 `segment` 推理抛异常时 emit `warning` 并继续排空后续队列（覆盖 Review Focus #2）。

- [ ] **Step 1: 编写失败测试 `python/test_asr_stream.py`**
  - 覆盖用例：
    1. `test_vad_finalize_and_preroll`：前置静音 → 语音（`>= 250ms`）→ 静音（`>= 900ms`），断言 emit `segment` 且时间戳含 `preroll_ms` 偏移、`done.has_timestamps is True`。
    2. `test_short_noise_ignored`：`< 250ms` 脉冲不触发 `segment`。
    3. `test_max_utterance_force_split`：持续语音达 `15.0s` 时自动切出 `segment` 并重置缓冲。
    4. `test_stop_and_eof_flush_tail`：`{"cmd":"stop"}` 及直接 EOF 均将剩余 `>= 250ms` 语音冲洗为 `segment` 并 emit `done`。
    5. `test_partial_coalescing_and_finalize_priority`：阻塞首次 `transcribe_fn` 期间连续推送多份 `partial` 触发音频与一次静音定稿，断言 `finalize_queue` 优先执行且中间草稿被合并覆盖、未重复排队。
    6. `test_invalid_frames_rejected_safely`：非 16kHz、奇数字节、`128*1024 + 2` 字节、损坏 base64、非法 JSON 均 emit `warning` 且不影响后续合法帧转写。
    7. `test_partial_error_does_not_kill_session`：首次 `partial` 抛 `RuntimeError`，后续定稿正常输出 `segment` 与 `done`（Review Focus #2）。
    8. `test_write_pcm16_wav_cleans_up_on_error`：上下文内抛异常后临时 `.wav` 已删除（Review Focus #2）。
- [ ] **Step 2: 运行测试确认失败**
  - Run: `python3 -m unittest python/test_asr_stream.py -v`
  - Expected: FAIL（`FileNotFoundError` / 找不到 `asr_stream_core.py`）。
- [ ] **Step 3: 实现纯标准库 `python/asr_stream_core.py`**
  - 使用 `threading.Condition` 协调 `latest_partial` 单槽与 `collections.deque` 定稿队列；使用 `array('h')`（小端平台校验 `sys.byteorder == "little"`，否则 `byteswap()`）或 `struct.iter_unpack('<h', pcm_bytes)` 计算 RMS；严格保证无任何第三方 import。
- [ ] **Step 4: 运行测试验证通过**
  - Run: `python3 -m unittest python/test_asr_stream.py -v`
  - Expected: 全部 8 项 PASS。
- [ ] **Step 5: Commit**
  - `git add python/asr_stream_core.py python/test_asr_stream.py`
  - `git commit -m "feat(python): add stdlib streaming VAD and coalesced backpressure core"`

---

### Task 4: 双引擎 Python 助手新增 `stream` 子命令

**Files:**
- Modify: `python/asr_helper.py`
- Modify: `python/qwen_audio_helper.py`
- Modify: `python/test_asr_stream.py`

**Interfaces:**
- Consumes: `asr_stream_core.run_stream_loop`、`asr_stream_core.write_pcm16_wav`。
- Produces:
  - `python/asr_helper.py stream --model <name> --language <auto|zh|en|ja> --device <auto|cpu|cuda> --cache-dir <dir> [--vad-threshold <float>] [--partial-interval-ms <int>]`
    - 暴露函数 `run_stream(model_name, language="auto", device="cpu", cache_dir="", vad_threshold=0.012, partial_interval_ms=800, model_cls=None, stdin_iter=None, emit_fn=emit)`；只加载一次 `WhisperModel`（保留 `auto` 下 CUDA 失败回退 CPU `int8` 与 `warning`）；成功后 emit `{"event":"ready","device_used":...}`；每次 `transcribe_fn` 优先用 `write_pcm16_wav` 写临时 `.wav` 并传 `vad_filter=False`（`finally` 自动删文件）。
  - `python/qwen_audio_helper.py stream --backend mlx|torch --model-dir <dir> --language <str> --device <auto|cpu|cuda|mps> [--vad-threshold <float>] [--partial-interval-ms <int>]`
    - 暴露函数 `run_asr_stream(backend, model_dir, language="auto", device="auto", vad_threshold=0.012, partial_interval_ms=1200, mlx_stt_loader=None, torch_mod=None, qwen_asr_cls=None, stdin_iter=None, emit_fn=emit)`；只加载一次模型（保留 `mlx` Metal、`torch` CUDA/MPS 回退 CPU 与 `warning`）；成功后 emit `{"event":"ready","device_used":...}`；`transcribe_fn` 使用 `write_pcm16_wav`（不走 `av` 预解码），`mlx` 调 `model.generate(wav_path, ...)`，`torch` 调 `model.transcribe(audio=wav_path, ...)`，临时 `.wav` 于 `finally` 删除。
    - 注：两个脚本同目录导入 `asr_stream_core` 时需兼容直接脚本启动（`python3 <scriptsDir>/asr_helper.py stream`），`sys.path` 若无脚本所在目录则先补入（Python 直接执行脚本默认含脚本目录，但 `importlib` 单元测试时需兼容）。

- [ ] **Step 1: 在 `python/test_asr_stream.py` 补充双引擎桩测试**
  - `test_asr_helper_stream_ready_partial_segment_done`：使用 fake `WhisperModel`（验证只实例化一次、`cuda` 自动回退 `cpu` 发 `warning`、事件顺序为 `ready` → `segment` → `done`、`has_timestamps=True`、不残留临时 `.wav`）。
  - `test_qwen_audio_helper_stream_mlx_and_torch`：分别测 `mlx` 与 `torch`（验证只加载一次模型、不调用 `av`、`ready` → `segment` → `done`、异常或完成后临时 `.wav` 已删除）。
- [ ] **Step 2: 运行新增测试确认失败**
  - Run: `python3 -m unittest python/test_asr_stream.py -v`
  - Expected: FAIL（`AttributeError: module has no attribute 'run_stream' / 'run_asr_stream'`）。
- [ ] **Step 3: 实现 `asr_helper.py` 的 `run_stream` + `stream` 子命令，以及 `qwen_audio_helper.py` 的 `run_asr_stream` + `stream` 子命令**
  - 确保 `asr_helper.py` `transcribe` 与 `qwen_audio_helper.py` `asr`/`tts` 行为零改动。
  - 确保 `qwen_audio_helper.py` `main()` 仍用 `translate_runtime_error(exc)` 兜底异常。
- [ ] **Step 4: 运行 Python 全套相关单元测试**
  - Run: `python3 -m unittest python/test_asr_stream.py python/test_media_helpers.py python/test_qwen_audio_helper.py python/test_vlm_helpers.py -v`
  - Expected: 全部 PASS。
- [ ] **Step 5: Commit**
  - `git add python/asr_helper.py python/qwen_audio_helper.py python/test_asr_stream.py`
  - `git commit -m "feat(python): add stream subcommand to asr_helper and qwen_audio_helper"`

---

### Task 5: Go 流式会话管理与并发槽共享

**Files:**
- Modify: `internal/media/service.go:62-67,240-245`
- Modify: `internal/media/asr.go:46-55,311-319`
- Create: `internal/media/asr_stream.go`
- Create: `internal/media/asr_stream_test.go`

**Interfaces:**
- Consumes: `task.ProcessSpec.OnStdin`、`resolveQwenAudioRuntime`、`buildQwenOfflineEnv`、`buildEnv`、`FormatSRT`。
- Produces:
  - `ASRStreamRequest`：`Engine`, `Model`, `ModelID`, `Language`, `Device`（JSON tag 与 `ASRRequest` 一致）。
  - `ASREvent` 新增字段：`IsFinal bool`（`json:"is_final,omitempty"`）、`HasTimestamps bool`（`json:"has_timestamps,omitempty"`）；`Event` 支持 `"ready" | "progress" | "warning" | "partial" | "segment" | "done" | "error"`。
  - `(*Service).StartASRStream(ctx context.Context, req ASRStreamRequest, onEvent func(ASREvent)) error`
  - `(*Service).PushASRStreamChunk(pcmBase64 string) error`
  - `(*Service).StopASRStream() (ASRResult, error)`
  - `StopASR()` 与 `StopAll()`：若有活跃流，加写锁关闭 `stdinW` 并立即 `cancel()`。
  - 常量：`maxASRStreamChunkBytes = 128 * 1024`、`asrStreamStopGrace = 30 * time.Second`。

- [ ] **Step 1: 编写失败测试 `internal/media/asr_stream_test.go`**
  - 覆盖用例：
    1. `TestASRStreamConcurrencyConflictWithFileASR`：流活跃期间 `Transcribe` 返回 `asr_busy`；文件转写活跃期间 `StartASRStream` 返回 `asr_busy`。
    2. `TestASRStreamPushChunkValidation`：无活跃会话、空 base64、非法 base64、奇数字节、超过 `128 * 1024` 字节均返回错误且不写入管道。
    3. `TestASRStreamHappyPathAndSRT`：模拟 `progress` → `ready` → `partial` → `segment` → `done`，验证 `onEvent` 收到完整事件、`PushASRStreamChunk` 写出合规 JSONL、`StopASRStream` 写入 `{"cmd":"stop"}\n` 并关闭 `stdinW`、返回 `ASRResult{HasTimestamps: true, SRT: ...}`。
    4. `TestASRStreamStoppingAndDoubleStopSafe`：调用 `StopASRStream` 期间再调 `PushASRStreamChunk` 或二次 `StopASRStream` 均安全报错且不 panic/死锁（Review Focus #1）。
    5. `TestASRStreamSubprocessCrashEmitsErrorAndCleansSlot`：子进程未发 `done` 即异常退出，断言 `onEvent` 收到 `event:"error"`、`PushASRStreamChunk` 返回错误、`s.asrActive` 复位后可立刻再次 `StartASRStream`（Review Focus #5）。
    6. `TestASRStreamStopASRBeforeReadyCancelsCleanly`：在收到 `ready` 前调用 `StopASR()` / `StopAll()`，关闭 `stdinW` 并取消子进程，不卡死且释放并发槽（Review Focus #4）。
    7. `TestASRStreamWindowsMLXRejected`：`goos="windows"` + `format="mlx"` 拒绝启动并同步返回中文错误。
- [ ] **Step 2: 运行测试确认失败**
  - Run: `go test -v ./internal/media -run TestASRStream`
  - Expected: FAIL（`StartASRStream` / `PushASRStreamChunk` / `StopASRStream` 未定义）。
- [ ] **Step 3: 实现 `internal/media/service.go`、`internal/media/asr.go`、`internal/media/asr_stream.go`**
  - `asrStreamSession` 内部用 `writeMu sync.Mutex` 串行化写入/关闭 `stdinW` 并维护 `closed bool` 与 `stopping bool`，杜绝并发写已关闭管道。
  - `StartASRStream` 同步校验参数/环境并通过 `startedCh` 等待 `OnStdin` 触发或启动失败立即返回错误（注：假 runner 测试若同步返回错误不调 `OnStdin`，`defer` 关闭 `doneCh` 会立即唤醒 `StartASRStream` 返回启动错误）。
  - 正常 `StopASRStream()` 等待 `doneCh` 最长 `30s`，超时后 `cancel()` 强杀并等待收尾；`StopASR()` 立即置 `closed`、关 `stdinW` 并 `cancel()`。
  - 若 `stop` 收到的 `done` 缺少 `segments`，用已收集的 `segment` 列表补齐，统一设置 `HasTimestamps = true` 并调用 `FormatSRT`。
  - 注：同步在 `task.Manager` 注册轻任务（`s.tasks.StartLight(KindASR, ...)` / `FinishLight`），与文件 ASR 一致。
- [ ] **Step 4: 运行测试验证通过（带竞态检测）**
  - Run: `go test -v -race ./internal/media`
  - Expected: PASS。
- [ ] **Step 5: Commit**
  - `git add internal/media/service.go internal/media/asr.go internal/media/asr_stream.go internal/media/asr_stream_test.go`
  - `git commit -m "feat(media): add real-time ASR stream session manager sharing asrActive slot"`

---

### Task 6: Wails RPC 绑定与前端 API 封装

**Files:**
- Modify: `app.go:820-835`
- Regenerate: `frontend/wailsjs/go/main/App.js`、`frontend/wailsjs/go/main/App.d.ts`、`frontend/wailsjs/go/models.ts`
- Modify: `frontend/src/lib/wails.ts:271-290,603-615`

**Interfaces:**
- Consumes: `media.StartASRStream`、`media.PushASRStreamChunk`、`media.StopASRStream`。
- Produces:
  - Go 绑定：`ASRStartStream(req media.ASRStreamRequest) error`、`ASRPushAudioChunk(pcmBase64 string) error`、`ASRStopStream() (media.ASRResult, error)`（注：`ASRStartStream` 中回调仍推送 `eventMediaASREvent`）。
  - TS 类型与封装：`ASRStreamRequest`、`ASREventPayload`（补齐 `is_final?: boolean`、`has_timestamps?: boolean`，`event` 增加 `'ready' | 'partial' | 'error'`）、`wailsApi.media.startASRStream`、`wailsApi.media.pushASRChunk`、`wailsApi.media.stopASRStream`。

- [ ] **Step 1: 在 `app.go` 新增 3 个绑定方法（仿照 `ASRTranscribe` 使用 `beginOp()` / `rpcError()`）**
  - `ASRStartStream(req media.ASRStreamRequest) error`：注意 `beginOp()` 的 `done()` 只包住启动同步阶段（不可 defer 在 `StartASRStream` 返回前结束？实际上 `StartASRStream` 启动后台 goroutine 后立即返回，应用退出时 `a.media.StopAll()` 会清理活跃流，所以 `defer done()` 包住同步启动即可，避免长期阻塞应用退出或重操作门控）。
  - `ASRPushAudioChunk(pcmBase64 string) error`
  - `ASRStopStream() (media.ASRResult, error)`
- [ ] **Step 2: 重新生成 Wails 绑定并恢复 `frontend/wailsjs/runtime/` 文件权限**
  - Run: `wails generate module && chmod 644 frontend/wailsjs/runtime/package.json frontend/wailsjs/runtime/runtime.d.ts frontend/wailsjs/runtime/runtime.js`
  - Expected: `App.d.ts` 包含 `ASRStartStream` / `ASRPushAudioChunk` / `ASRStopStream`，`models.ts` 包含 `media.ASRStreamRequest`。
- [ ] **Step 3: 更新 `frontend/src/lib/wails.ts`**
  - 导出 `ASRStreamRequest`，扩展 `ASREventPayload`，在 `wailsApi.media` 添加 `startASRStream`、`pushASRChunk`、`stopASRStream`。
- [ ] **Step 4: 校验 Go 编译与前端类型检查**
  - Run: `go build . && npm --prefix frontend run type-check`
  - Expected: 均退出码 0（若 `go build .` 生成临时二进制则立刻删除 `mlx-workbench` 或改用 `go test -c` / `go vet ./...` 验证）。
- [ ] **Step 5: Commit**
  - `git add app.go frontend/wailsjs/go/main/App.js frontend/wailsjs/go/main/App.d.ts frontend/wailsjs/go/models.ts frontend/src/lib/wails.ts`
  - `git commit -m "feat(bindings): expose ASRStartStream, ASRPushAudioChunk, and ASRStopStream"`

---

### Task 7: 前端麦克风采集与 16kHz 重采样模块

**Files:**
- Create: `frontend/src/lib/micAudioMath.ts`
- Create: `frontend/src/lib/micAudioMath.test.ts`
- Create: `frontend/src/lib/micRecorder.ts`

**Interfaces:**
- Produces:
  - `micAudioMath.ts`（纯 TS，无 DOM 依赖）：
    - `TARGET_SAMPLE_RATE = 16000`、`CHUNK_SAMPLES = 4096`。
    - `resampleTo16k(input: Float32Array, inputRate: number): Float32Array`（线性重采样，rate 相同直接返回副本）。
    - `float32ToPCM16Bytes(samples: Float32Array): Uint8Array`（限幅 `[-1, 1]` 并输出小端 Int16 字节数组）。
    - `calcRMS(samples: Float32Array): number`（`0..1`）。
    - `bytesToBase64(bytes: Uint8Array): string`（无 `Buffer` 依赖，兼容浏览器与 Node）。
    - `createPCMChunker(chunkSamples = 4096)`：返回 `{ push(samples: Float32Array): Float32Array[]; flush(): Float32Array | null }`。
  - `micRecorder.ts`：
    - `translateMicError(err: unknown, isWindows: boolean): string`（中文错误指引：`NotAllowedError` / `NotFoundError` / `NotReadableError` 及默认兜底）。
    - `createMicRecorder(opts: { onChunk: (pcmBase64: string) => void | Promise<void>; onLevel: (level: number) => void; onError: (message: string) => void; isWindows?: boolean }): { start(): Promise<void>; stop(): Promise<void>; isActive(): boolean }`。
      - `start()` 调 `getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } })`。
      - 优先用 Blob URL 加载内联 `AudioWorkletNode`，若抛错则自动回退 `ScriptProcessorNode(4096, 1, 1)` 并撤销 Blob URL。
      - 用串行 Promise 链（`pushChain`）排队每次 `onChunk` 调用；`stop()` 先断开节点、`flush()` 尾帧、**`await pushChain` 确保尾帧推送完毕**后再停止所有 `MediaStreamTrack` 并关闭 `AudioContext`。

- [ ] **Step 1: 编写失败测试 `frontend/src/lib/micAudioMath.test.ts`**
  - 使用 Node 内置 `node:test` + `node:assert/strict`：
    - 验证 48kHz → 16kHz（3:1）与 44.1kHz → 16kHz 输出长度与值连续、不越界（Review Focus #3）。
    - 验证 `float32ToPCM16Bytes` 对 `-1.5 / -1 / 0 / 1 / 1.5` 的削波与小端编码字节长度（始终偶数）。
    - 验证 `createPCMChunker(4096)` 跨块拼接不丢样本，`flush()` 输出剩余不足 4096 的尾音，再次 `flush()` 返回 `null`。
    - 验证 `bytesToBase64` 往返解码一致、`calcRMS` 静音为 `0` 且满幅方波为 `1`。
- [ ] **Step 2: 运行测试确认失败**
  - Run: `node --experimental-strip-types --test frontend/src/lib/micAudioMath.test.ts`
  - Expected: FAIL（找不到 `./micAudioMath.ts`）。
- [ ] **Step 3: 实现 `micAudioMath.ts` 与 `micRecorder.ts`**
  - `micRecorder.ts` 不引用 Vue / Pinia，保持纯采集封装，避免内存泄漏（所有 Blob URL、Track、`AudioContext` 在 `stop()` 与 `start()` 失败分支均释放）。
- [ ] **Step 4: 运行测试与前端类型检查**
  - Run: `node --experimental-strip-types --test frontend/src/lib/micAudioMath.test.ts && npm --prefix frontend run type-check`
  - Expected: PASS。
- [ ] **Step 5: Commit**
  - `git add frontend/src/lib/micAudioMath.ts frontend/src/lib/micAudioMath.test.ts frontend/src/lib/micRecorder.ts`
  - `git commit -m "feat(frontend): add 16kHz PCM mic recorder with AudioWorklet fallback"`

---

### Task 8: `stores/voice.ts`、`VoiceView.vue` 实时转写 UI 与全量回归验证

**Files:**
- Modify: `frontend/src/stores/voice.ts`
- Modify: `frontend/src/views/VoiceView.vue`

**Interfaces:**
- Consumes: `wailsApi.media.{startASRStream,pushASRChunk,stopASRStream}`、`createMicRecorder`、`envStore.qwenAudioProvider`。
- Produces:
  - `useVoiceStore` 新增状态：`asrStreamState`（`'idle' | 'loading' | 'listening' | 'stopping'`）、`asrPartialText`、`asrMicLevel`。
  - 新增动作：`startASRStream(req: ASRStreamRequest): Promise<boolean>`、`pushASRChunk(pcmBase64: string): Promise<void>`、`stopASRStream(): Promise<ASRResult | null>`。
  - 监听 `media:asr_event`：`ready` → `asrStreamState = 'listening'`（若已进入 `stopping`/`idle` 则忽略）；`partial` → 更新 `asrPartialText`；`segment` → 追加 `asrSegments` 并清空 `asrPartialText`；`error` → 置 `asrError`（非 `loading` 取消时）并复位状态；`warning` → 更新 `asrWarning`。
  - `VoiceView.vue` ASR Tab 新增「**文件转写 / 实时麦克风**」模式切换：
    - 保留相同的识别引擎、本地 `Qwen3-ASR` 模型、识别语言、计算设备配置与环境安装横幅；
    - 当 `asrEngine === 'qwen3-asr'` 且 `envStore.qwenAudioProvider.toLowerCase().includes('cpu')` 时展示轻提示（兼容 `"cpu"` 与 `"cuda (回退cpu)"`）；
    - 实时模式流程：点击「开始说话」→ 调 `startASRStream(req)`（置 `'loading'`，显示“模型加载中，就绪后自动开始收音…”）→ 收到 `ready` 自动启动 `micRecorder.start()` 开始收音并刷新音量电平条；若 `loading` 阶段用户点停止或切离模式/页面，立即取消会话且不留错误卡片（Review Focus #4）；
    - 「转写结果与时间轴」底部追加弱化样式的 `asrPartialText` 草稿行（带“识别中”徽标），定稿后自动进入 `asrSegments` 并支持复制全文、导出 TXT 与导出 SRT（`has_timestamps === true`）；
    - `onUnmounted` 与模式切换 watch 自动调用停止并清理 `micRecorder` 与流会话。
    - 保持 TTS Tab 现有纯 `Qwen3-TTS` 逻辑零改动。

- [ ] **Step 1: 实现 `frontend/src/stores/voice.ts` 流式状态与事件处理**
  - `asrRunning` 在文件转写或流式活跃（`asrStreamState !== 'idle'`）期间均为 `true`（便于按钮状态一致性），或在 `VoiceView.vue` 中严格按模式禁用切换。
  - 确保 `stopASRStream()` 在 `loading` 阶段也能安全结束并复位 `asrStreamState = 'idle'`、`asrPartialText = ''`、`asrMicLevel = 0`。
- [ ] **Step 2: 更新 `frontend/src/views/VoiceView.vue` 的 ASR Tab**
  - 增加 `asrMode = ref<'file' | 'mic'>('file')` 切换条、录音控制区（开始说话 / 停止并定稿、状态徽标、实时电平条）、CPU `Qwen3-ASR` 轻提示、`partial` 草稿行及 `onUnmounted` / 模式切换清理。
  - 当 `micRecorder.start()` 失败（例如用户拒绝授权）时，显示中文错误提示并立刻调用 `stopASRStream()` 回收后端常驻进程。
- [ ] **Step 3: 运行全套回归验证**
  - Run: `plutil -lint build/darwin/Info.plist build/darwin/Info.dev.plist build/darwin/entitlements.plist`
  - Run: `python3 -m unittest python/test_asr_stream.py python/test_media_helpers.py python/test_qwen_audio_helper.py python/test_vlm_helpers.py -v`
  - Run: `node --experimental-strip-types --test frontend/src/lib/micAudioMath.test.ts`
  - Run: `npm --prefix frontend run type-check && npm --prefix frontend run build`
  - Run: `go test -timeout 60s ./...`（如沙箱拦截回环 TCP，对 `internal/env` 与 `internal/server` 脱离沙箱重跑；若复现既有 `windows_server_test.go` 偶发失败如实标注）
  - Expected: 全部通过。
- [ ] **Step 4: Commit**
  - `git add frontend/src/stores/voice.ts frontend/src/views/VoiceView.vue`
  - `git commit -m "feat(ui): add real-time microphone streaming ASR tab and live draft view"`

---

## Self-Review Checklist（编写后自检）
- **Spec 覆盖**：§5.1→Task 1；§5.2→Task 2；§5.3→Task 3；§5.4→Task 4；§5.5→Task 5 & Task 6；§5.6→Task 7 & Task 8；§7 验证策略全部落地。
- **接口一致性**：`OnStdin func(stdin io.WriteCloser)`、`run_stream_loop` / `write_pcm16_wav`、`StartASRStream` / `PushASRStreamChunk` / `StopASRStream`、`ASRStartStream` / `ASRPushAudioChunk` / `ASRStopStream`、`startASRStream` / `pushASRChunk` / `stopASRStream` 全链路同名一致。
- **Review Focus 全覆盖**：5 条边界场景均已落入对应任务的测试/实现要点。
- **无无关变更**：显式声明不碰已重构的纯 `Qwen3-TTS` 逻辑与 `internal/model/scanner.go`。
