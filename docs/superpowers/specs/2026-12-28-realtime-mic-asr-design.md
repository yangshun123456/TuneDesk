# TuneDesk 实时麦克风流式转写（边说话边出字）设计文档

**日期**：2026-12-28  
**状态**：已批准（含 macOS `wails://` 前置实测门禁：若实测不可用，立即停下汇报并共同选择替代方案）  
**关联前序文档**：[2026-12-25-multimodal-asr-tts-vlm-design.md](./2026-12-25-multimodal-asr-tts-vlm-design.md)、[2026-12-25-qwen-audio-local-models-design.md](./2026-12-25-qwen-audio-local-models-design.md)

---

## 1. 背景与目标

用户希望在 TuneDesk 的「语音工具 → 语音转文字（ASR）」页面中，除上传本地音频文件外，支持**直接用麦克风边说话边出字**，并且**同时兼容 `faster-whisper` 与 `Qwen3-ASR` 两种引擎**（方案 A）。

**目标**：
1. 在 `VoiceView.vue` 的 ASR Tab 增加「**文件转写 / 实时麦克风**」模式切换。
2. 前端通过 WebView 原生 `getUserMedia` + Web Audio 采集 16kHz 单声道 `Int16` PCM 分片，经 Wails RPC 持续喂给 Go 控制面（**不新开 HTTP / WebSocket 端口**）。
3. Go 控制面复用现有 `task.RunProcess` 跨平台进程树隔离机制（给 `task.ProcessSpec` 增加可选 `Stdin io.Reader`），拉起**常驻加载好模型的 ASR Python 子进程**（`asr_helper.py stream` 或 `qwen_audio_helper.py stream`），通过 `stdin/stdout` JSONL 双向通信。
4. 说话期间实时推送 `partial`（草稿文本，原地覆盖更新），检测到静音停顿（默认约 `0.9s`）、达到单句最长窗口（`15s`）或用户点击停止时推送 `segment`（正式定稿段，带相对于会话开始的起止秒数），结束后支持复制纯文本、导出 TXT 与 SRT。
5. 补齐 macOS [Info.plist](../../../build/darwin/Info.plist) 与 `build/darwin/Info.dev.plist` 的 `NSMicrophoneUsageDescription` 权限声明，以及 Hardened Runtime 签名所需的 `build/darwin/entitlements.plist`（并在 [package-dmg.sh](../../../scripts/package-dmg.sh) Developer ID 签名分支挂载）。

---

## 2. 非目标与反目标

### 非目标（本期不做）
- 不做唤醒词、后台常驻监听或系统级全局听写悬浮窗。
- 不将实时麦克风原始录音持久化落盘（临时单句 `.wav` 在推理完立即删除）。
- 不接入 TTS `Base` 参考音频麦克风直录（留作后续小迭代）。
- 不引入 `sounddevice` / `pyaudio` / `portaudio` 等新增 Python/C 音频依赖。
- 不在本期修改 `internal/model/scanner.go` 子目录 `*.safetensors` 扫描逻辑（上轮已单独报告，待用户决定是否另修）。

### 反目标（严禁出现）
- **严禁遗留孤儿常驻子进程**：点击停止、麦克风断开、切换离开 `VoiceView` 或退出应用时，必须释放麦克风轨、关闭 `stdin` 并确保进程树完全回收。
- **严禁慢设备草稿积压 OOM**：`partial` 推理必须采用**单槽合并覆盖（coalesced slot）**，严禁把中间草稿塞进无界队列导致 CPU 机器越说越卡。
- **严禁并发双跑**：实时麦克风会话与文件转写共享同一个 ASR 并发槽（`s.asrActive` / `s.asrCancel`，上限为 1），互不抢占重任务互斥锁（允许与本地 API 服务并行）。
- **严禁破坏现有文件转写行为**：`ASRTranscribe` 与 `asr_helper.py transcribe` / `qwen_audio_helper.py asr` 接口与行为零改动。
- **严禁未经校验接受任意大小 PCM 帧**：Go 端限制单帧 base64 解码上限（如 `128 KiB`，约 4 秒 16kHz 单声道 Int16），超限直接拒绝。

---

## 3. 硬件与平台约束

- **macOS (`WKWebView`, Apple Silicon)**：
  - `build/darwin/Info.plist`（正式打包）与 `build/darwin/Info.dev.plist`（`wails dev`，保留 `NSAllowsLocalNetworking`）均必须新增 `NSMicrophoneUsageDescription`，否则 TCC 会拒绝访问且不弹窗。
  - Developer ID + Hardened Runtime（`--options runtime`）签名必须通过 `build/darwin/entitlements.plist` 声明 `com.apple.security.device.audio-input = true`，仅挂在 `${APP_BUNDLE}` 上（不挂在 `uv` 二进制上）。
  - Wails v2.17.1 的 `WailsContext.m` 未实现 `webView:requestMediaCapturePermissionForOrigin:...`，按 Apple 官方文档，未实现时系统默认为 `WKPermissionDecisionPrompt`（正常弹窗请求权限）。
  - **真机冒烟实测结论（2026-12-28 已通过）**：使用独立最小 Wails v2.17.1 `.app`（`wails://wails/` + `NSMicrophoneUsageDescription`）实测：
    - 直接执行 `Contents/MacOS/<bin>` 会继承终端/父进程 TCC 上下文并立即报 `NotAllowedError`；
    - 通过 LaunchServices（`open` / 双击 `.app`）启动时正常弹出系统授权框，返回 `isSecureContext: true`、`hasMediaDevices: true`、`hasGetUserMedia: true`、`hasAudioContext: true`、`hasAudioWorklet: true`、`getUserMediaTest: "ok"`、`tracks: 1`（**无需切换备选方案**）。
    - 注意：本地排查麦克风权限时应通过 `open` 启动 `.app`，不要直接运行 `Contents/MacOS/` 内部二进制。
  - `faster-whisper`（CPU `int8`）与 `Qwen3-ASR`（`mlx-audio` Metal）均可较流畅实时出字。
- **Windows (`WebView2`, amd64)**：
  - 依赖系统「隐私和安全性 → 麦克风 → 允许桌面应用访问麦克风」及 WebView2 首次弹窗授权。
  - **NVIDIA CUDA**：`qwen-audio-venv`（`cuda`）和 `faster-whisper` 均可较流畅实时出字。
  - **AMD / CPU（如 RX 6750 GRE，`qwen-audio-venv` 为纯 CPU）**：推荐实时模式优先选 `faster-whisper tiny` / `base`（`int8`）；若用户选中 `Qwen3-ASR` + `CPU`，UI 展示轻提示“当前为纯 CPU 模式，Qwen3-ASR 实时识别可能明显滞后，建议优先选 faster-whisper tiny/base”。
- **Python 依赖**：新增共享核心模块 `python/asr_stream_core.py` 必须为**纯标准库**实现（自动由 `python/embed.go` 的 `//go:embed *.py` 打包同步），不修改任何虚拟环境依赖清单。

---

## 4. 方案对比（Approaches）

| 维度 | 方案 A（已选定） | 方案 B（未选） | 方案 C（未选） |
| --- | --- | --- | --- |
| 采集方式 | WebView `getUserMedia` + Web Audio 采 16kHz Int16 PCM | 同左 | Python `sounddevice` 直采 |
| 引擎覆盖 | `faster-whisper` + `Qwen3-ASR` 双引擎 | 仅 `faster-whisper` | 双引擎 |
| 额外依赖 | 零新增（纯标准库 + 浏览器 API） | 零新增 | 需打包 `portaudio` + `sounddevice` |
| 跨平台成本 | macOS 加 `Info.plist` 键，双端原生授权 | 同左 | Windows/macOS 音频驱动坑多 |
| 取舍 | 体验完整、零新依赖、架构统一 | 改动更小但 Qwen3-ASR 不能实时用 | 打包与权限维护成本高 |

---

## 5. 分模块详细设计

### 5.1 macOS 权限与签名配置（`build/darwin/Info.plist`、`Info.dev.plist`、`entitlements.plist`、`scripts/package-dmg.sh`）
- `build/darwin/Info.plist` 与新增 `build/darwin/Info.dev.plist`（保留 Wails 默认 dev 模板中的 `NSAppTransportSecurity.NSAllowsLocalNetworking = true` 及 `LSMinimumSystemVersion = 13.5`）均新增：
  ```xml
  <key>NSMicrophoneUsageDescription</key>
  <string>TuneDesk 需要使用麦克风进行本地实时语音转文字，音频仅在本机处理。</string>
  ```
- 新增 `build/darwin/entitlements.plist`（仅包含麦克风采集权限，不添加多余放宽项）：
  ```xml
  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0">
  <dict>
      <key>com.apple.security.device.audio-input</key>
      <true/>
  </dict>
  </plist>
  ```
- `scripts/package-dmg.sh` 的 Developer ID 签名分支仅对 `${APP_BUNDLE}` 追加 `--entitlements "${ROOT_DIR}/build/darwin/entitlements.plist"`（`Contents/Resources/bin/uv` 不挂载该 entitlement）。
- 注：macOS 打包或 `wails dev` 均需重新构建 `.app` 才生效，且验证 Hardened Runtime 签名包而非仅测 ad-hoc 包。

### 5.2 Go 进程管道扩展（`internal/task/process.go`）
- `ProcessSpec` 新增可选回调 `OnStdin func(stdin io.WriteCloser)`（**不使用** `Stdin io.Reader` 传 `*io.PipeReader`，避免 Go `os/exec` 启动内部 copy goroutine 后在子进程崩溃且写端未关闭时卡死 `cmd.Wait()`）。
- `RunProcess` 在 `spec.OnStdin != nil` 时内部调用 `os.Pipe()` 创建 `(stdinR, stdinW)`：
  - 将 `cmd.Stdin = stdinR`（真实 `*os.File`，`os/exec` 直接传句柄，无额外 copy goroutine）。
  - 在 `cmd.Start()` 失败时关闭 `stdinR` 与 `stdinW`，不调用 `spec.OnStdin`。
  - 在 `onWait`（`cmd.Start()` 成功后立即执行，Unix/Windows 行为一致）中**立即关闭父进程侧 `stdinR`**，随后调用 `spec.OnStdin(stdinW)` 将写端所有权移交给调用方；这样子进程异常退出时内核立刻断开管道，写 `stdinW` 会立即得到 broken pipe / `EPIPE`，`cmd.Wait()` 立即返回绝不死锁。
  - `spec.OnStdin == nil` 时行为完全不变。

### 5.3 共享纯标准库流式 VAD 与调度器（`python/asr_stream_core.py`）
两个 Python 助手共同导入，统一协议与背压控制：

- **输入协议（`stdin`，UTF-8 单行 JSON）**：
  - `{"cmd":"audio","pcm_b64":"<base64 int16 le mono>","sample_rate":16000}`
  - `{"cmd":"stop"}`（或 `stdin` EOF 视为停止并刷完剩余语音）
- **输出协议（原始 `_REAL_STDOUT`，UTF-8 单行 JSON）**：
  - `{"event":"progress","message":"..."}`（加载模型中）
  - `{"event":"ready","device_used":"cpu|cuda|mps|mlx"}`（模型加载完成，前端可提示“正在聆听”）
  - `{"event":"warning","message":"..."}`（如设备回退或队列满丢弃提示）
  - `{"event":"partial","start":0.0,"end":2.4,"text":"..."}`（当前未定稿语句草稿）
  - `{"event":"segment","start":0.0,"end":3.1,"text":"..."}`（定稿语句，相对会话起点秒数）
  - `{"event":"done","text":"...","language":"...","duration_sec":12.3,"device_used":"...","has_timestamps":true,"segments":[...]}`
  - `{"event":"error","message":"中文可读错误"}`
- **双线程背压模型**：
  - **读取线程**：解析 `stdin` JSONL → 校验 `sample_rate == 16000`、`len(pcm_bytes) % 2 == 0` 且 `len(pcm_bytes) <= 128 * 1024` → 计算帧 RMS 能量（归一化 `0..1`）驱动简易状态机：
    - 默认阈值：`rms_threshold = 0.012`（支持 CLI `--vad-threshold` 覆盖）、`min_speech_ms = 250`、`silence_finalize_ms = 900`、`max_utterance_s = 15.0`、`preroll_ms = 250`（保留触发前 250ms 防吞字）。
    - 进入语音态后，每次累积到 `partial_interval_ms`（`faster-whisper` 默认 `800ms`，`Qwen3-ASR` 默认 `1200ms`）就**覆写**唯一的 `latest_partial` 槽（`(bytes, start_sec, end_sec)`），永不排队。
    - 语音后连续静音 `>= 900ms`（且总语音时长 `>= 250ms`）或单句缓冲达到 `15s` 时，清零当前句缓冲并将 `(bytes, start_sec, end_sec)` 放入有界定稿队列 `finalize_queue`（上限 `8` 句；满时合并到队尾或丢弃最旧并 emit 一次 `warning` 节流提示，避免 OOM）。
    - 收到 `stop` 或 EOF 时，若当前句缓冲存在有效语音（`>= 250ms`），推入 `finalize_queue` 并置 `stopping = True`。
  - **推理线程**：
    - 优先取出并执行 `finalize_queue` 中的定稿任务，调用注入的 `transcribe_fn(pcm_bytes)` → 非空文本则追加至汇总列表并 emit `segment`（`start`/`end` 取自 VAD 相对时间戳，故 **`has_timestamps` 为 `true`**，支持导出 SRT）。
    - 无定稿任务时，若存在新的 `latest_partial` 快照则取出并清空槽位（原子 swap），执行 `transcribe_fn` → 仅在结果与上次 `partial` 文本不同且非空时 emit `partial`。
    - 当 `stopping == True` 且 `finalize_queue` 已排空时 emit `done` 并退出 0。
- **PCM 辅助函数**：
  - `write_pcm16_wav(pcm_bytes, sample_rate=16000)` 上下文管理器：通过标准库 `wave` 写临时单声道 s16 PCM `.wav`，并在 `finally` 中安全删除。

### 5.4 Python 助手扩展
- **`python/asr_helper.py`**：
  - 新增子命令 `stream --model <tiny|base|small|medium|large-v3-turbo> --language <auto|zh|en|ja> --device <auto|cpu|cuda> --cache-dir <dir>`。
  - 启动后只初始化一次 `WhisperModel`（保留 `auto` 下 CUDA 缺库回退 CPU `int8` 与 `warning`）；成功后 emit `ready`；进入 `run_stream_loop(...)`。
  - `transcribe_fn(pcm_bytes)` 写入临时 `.wav`（或若存在 `numpy` 直接转 `float32 / 32768.0` 数组免写盘），调用 `model.transcribe(..., language=lang_arg, vad_filter=False)` 并拼接段落文本返回 `(text, detected_lang)`。
- **`python/qwen_audio_helper.py`**：
  - 新增子命令 `stream --backend mlx|torch --model-dir <dir> --language <str> --device <auto|cpu|cuda|mps>`。
  - 启动后只加载一次模型（保留 `mlx` Metal、`torch` CUDA/MPS 回退 CPU 与 `warning`）；成功后 emit `ready`；进入 `run_stream_loop(...)`。
  - `transcribe_fn(pcm_bytes)` 使用 `write_pcm16_wav` 写临时 16kHz `.wav`，`mlx` 调 `model.generate(wav_path, ...)`、`torch` 调 `model.transcribe(audio=wav_path, ...)`，返回 `(text, detected_lang)`（临时 `.wav` 在 `finally` 中删除）。
  - *备注*：`qwen_audio_helper.py` 的 `stream` 直接使用 `asr_stream_core.py`，不经过 `av` 预解码（前端已经输出 16kHz 单声道 Int16 PCM）。

### 5.5 Go 流式会话管理（`internal/media/asr_stream.go` & `app.go`）
- **`internal/media/service.go`**：
  - `Service` 增加流式会话状态：`asrStream *asrStreamSession`（受 `s.mu` 保护，与 `s.asrActive` 共用同一 ASR 并发槽）。
- **`internal/media/asr_stream.go`**：
  - `ASRStreamRequest`：`Engine string`（`"" | "faster-whisper" | "qwen3-asr"`）、`Model string`、`ModelID string`、`Language string`、`Device string`。
  - `ASREvent` 增加：`IsFinal bool`（`is_final,omitempty`）、`HasTimestamps bool`（`has_timestamps,omitempty`）；`Event` 支持 `"ready" | "progress" | "warning" | "partial" | "segment" | "done" | "error"`。
  - `StartASRStream(ctx context.Context, req ASRStreamRequest, onEvent func(ASREvent)) error`：
    - 复用现有引擎校验与 `resolveQwenAudioRuntime`（`qwen3-asr` 仍注入 `HF_HUB_OFFLINE=1`、按 `model_id` 查表解析目录、拒绝 Windows `mlx`）。
    - 检查 `s.asrActive` 防并发冲突，配置 `spec.OnStdin` 回调接收由 `task.RunProcess` 内部 `os.Pipe()` 创建的 `stdinW` 并配对 `startedCh`（同步等待子进程 `cmd.Start()` 结果），在后台 goroutine 运行 `s.runner()(runCtx, spec, onLine)`。
    - `cmd.Start()` 失败时直接同步返回启动/环境错误；运行期间的 `ready` / `progress` / `warning` / `partial` / `segment` / `done` / `error` 通过 `onEvent`（桥接到 `media:asr_event`）推送。
    - 子进程异常退出时，`RunProcess` 立即返回（无 `io.Pipe` copy goroutine 阻塞），后台 goroutine 负责关闭 `stdinW`（加写锁防止与 `PushASRStreamChunk` 并发写关闭）、清理 `s.asrActive` / `s.asrStream` 状态并向 `onEvent` 推送 `error` 事件。
  - `PushASRStreamChunk(pcmBase64 string) error`：
    - 校验活跃会话存在且未进入 `stopping`、解码 base64 验证非空、偶数字节且 `<= 128 KiB`。
    - 将 `{"cmd":"audio","pcm_b64":"...","sample_rate":16000}\n` 写入 `stdinW`（加写锁；若已关闭、broken pipe 或正在停止则返回明确错误）。
  - `StopASRStream() (ASRResult, error)`：
    - 标记 `stopping`、向 `stdinW` 写入 `{"cmd":"stop"}\n` 并关闭 `stdinW`；
    - 等待后台 goroutine 完成（最长宽限 `30s`，供 CPU 排空尾句），超时则调用 `cancel()` 强制回收进程树；
    - 返回完整 `ASRResult`（`Text`, `Language`, `DurationSec`, `DeviceUsed`, `HasTimestamps: true`, `Segments`, `SRT`）。
  - `StopASR()` 与 `StopAll()`：若有活跃流，直接关闭 `stdinW` 并 `cancel()` 立即终止，确保应用关闭零残留。
- **`app.go` 新增绑定**（同步 `frontend/wailsjs/` 与 `frontend/src/lib/wails.ts`）：
  - `ASRStartStream(req media.ASRStreamRequest) error`
  - `ASRPushAudioChunk(pcmBase64 string) error`
  - `ASRStopStream() (media.ASRResult, error)`

### 5.6 前端录音采集与交互（`frontend/src/lib/micRecorder.ts`、`stores/voice.ts`、`VoiceView.vue`）
- **`frontend/src/lib/micRecorder.ts`**：
  - 封装 `createMicRecorder({ onChunk, onLevel, onError })`：
    - `start()`：调用 `navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } })`。
    - 使用 `AudioContext` 采集 Float32 PCM，线性重采样至 `16000 Hz` 单声道 `Int16Array`；优先尝试 `AudioWorkletNode`（若因 CSP/WebView 限制失败自动回退 `ScriptProcessorNode`）。
    - 每累计 `4096` 样本（`256ms`）计算 RMS 音量回调 `onLevel(0..1)` 并以 base64 回调 `onChunk(b64)`。
    - `stop()`：冲洗剩余不足 4096 样本的尾巴 chunk 并**等待最后一次 `onChunk` 推送完成后**，再停止所有 `MediaStreamTrack` 并关闭 `AudioContext`（避免前端调用 `ASRStopStream()` 竞态抢在尾帧写入之前）。
    - 将 `NotAllowedError` / `NotFoundError` / `NotReadableError` 转为清晰中文提示（macOS 提示“系统设置 → 隐私与安全性 → 麦克风”；Windows 提示“Windows 设置 → 隐私和安全性 → 麦克风 → 允许桌面应用访问麦克风”）。
- **`frontend/src/stores/voice.ts`**：
  - 新增状态：`asrStreamState`（`'idle' | 'loading' | 'listening' | 'stopping'`）、`asrPartialText`、`asrMicLevel`。
  - 监听 `media:asr_event`：`ready` → `asrStreamState = 'listening'`；`partial` → 更新 `asrPartialText`；`segment` → 追加 `asrSegments` 并清空 `asrPartialText`；`error` → 置 `asrError` 并清理状态。
  - 新增方法：`startASRStream(req)`、`pushASRChunk(pcmBase64)`、`stopASRStream()`。
- **`frontend/src/views/VoiceView.vue`**：
  - 「语音转文字（ASR）」面板内增加模式切换：`文件转写` / `实时麦克风`。
  - 切到 `实时麦克风` 时：
    - 保留相同的「识别引擎」「本地 Qwen3-ASR 模型」「识别语言」「计算设备」配置与环境安装横幅；
    - AMD/CPU 下若选 `Qwen3-ASR`（按 `envStore.qwenAudioProvider.toLowerCase().includes('cpu')` 判断，兼容 `"cpu"` 与 `"cuda (回退cpu)"`），显示轻提示：“当前为 CPU 模式，Qwen3-ASR 实时识别可能明显滞后，建议优先选择 faster-whisper tiny / base”；
    - 替换文件选择器为简洁录音控制条：**「开始说话 / 停止并定稿」按钮 + 状态指示（待机 / 模型加载中 / 正在聆听 / 正在收尾）+ 实时音量电平条**；
    - 在「转写结果与时间轴」列表中，已定稿 `segment` 正常展示带时间戳文本，底部追加一条实时刷新的 `partial` 草稿行（弱化颜色 + “识别中”小标）。
    - 组件卸载（`onUnmounted`）或切换离开模式时自动停止麦克风采集并停止流会话。

---

## 6. 留给实现阶段的决策（我的默认选择）

1. **VAD 默认参数**：`rms_threshold = 0.012`、`min_speech_ms = 250`、`silence_finalize_ms = 900`、`max_utterance_s = 15.0`、`preroll_ms = 250`。
2. **`partial` 刷新节流**：`faster-whisper` 默认 `800ms`，`Qwen3-ASR` 默认 `1200ms`，避免过于频繁推理拖垮 CPU。
3. **启动前缓冲**：`getUserMedia` 在点击「开始说话」后立刻检查授权，**先发起 `ASRStartStream` 并等待收到 `ready` 再启动推送 PCM 分片**（或者先开麦显示音量并在 `ready` 前暂存至多 `2s` 音频，收到 `ready` 后立即补发——暂存 `0s` / 等 `ready` 才开始说话最简单清晰，UI 显示“模型加载中，就绪后自动开始收音…”）。
4. **定稿宽限时间**：`StopASRStream()` 等待子进程排空尾句最长 `30s`，超时强制 `cancel()` 终止。
5. **与 `scanner.go` 缺陷解耦**：上轮发现的 `scanner.go:552-554` 子目录 `*.safetensors` 误判 Bug 不混入本次提交，以免扩大变更范围。

---

## 7. 验证策略

- **Python 单元测试**：
  - 新增 `python/test_asr_stream.py`：
    - 测试 `asr_stream_core.py` 的 VAD 切句（静音 `>= 900ms` 触发 `segment`、`preroll` 保留、`< 250ms` 短噪声不误触发、`15s` 超长连续说话强制切句、`stop` 冲洗尾句）。
    - 测试背压合并：`latest_partial` 连续写入多次只执行最新一次，且 `finalize_queue` 优先于 `partial`。
    - 测试非法帧（非 16kHz、奇数字节、超大帧 `> 128 KiB`）被安全拒绝且不崩溃。
    - 桩测试 `asr_helper.py stream` 与 `qwen_audio_helper.py stream` 的 `ready` → `partial` → `segment` → `done` 事件协议及临时 WAV 清理。
- **Go 单元测试**：
  - `internal/task/process_test.go`：覆盖 `ProcessSpec.OnStdin` 传递数据、`cmd.Start()` 失败不回调且不泄漏管道、**子进程在写端仍打开时主动崩溃退出不死锁**且后续写入报错、取消时正确退出。
  - `internal/media/asr_stream_test.go`：覆盖并发冲突（文件 ASR 与实时流互斥）、`PushASRStreamChunk` 大小/奇数字节/未启动校验、`StopASRStream` 正常排空返回 `SRT` 与 `HasTimestamps=true`、子进程异常退出推送 `error` 事件、`StopASR`/`StopAll` 强杀清理、Windows `mlx` 拦截。
- **前端校验**：
  - `npm --prefix frontend run type-check && npm --prefix frontend run build` 通过。
- **回归测试**：
  - `python3 -m unittest` 全套通过；
  - `go test -timeout 60s ./...` 通过（既有 `windows_server_test.go` 竞态若复现如实标注）。
- **权限与签名核对**：
  - 确认 `build/darwin/Info.plist`、`build/darwin/Info.dev.plist`、`build/darwin/entitlements.plist` 均为有效 plist（`plutil -lint`）；
  - 确认 macOS `.app` 实机上 `window.isSecureContext` 与 `getUserMedia` 弹窗授权（实施前置冒烟检查）。
