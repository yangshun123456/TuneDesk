import {
  CHUNK_SAMPLES,
  bytesToBase64,
  calcRMS,
  createPCMChunker,
  float32ToPCM16Bytes,
  resampleTo16k,
} from './micAudioMath'

const WORKLET_PROCESSOR_NAME = 'tunedesk-pcm-capture'
const WORKLET_CODE = `
class TuneDeskPCMCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(new Float32Array(input[0]));
    }
    return true;
  }
}
registerProcessor('${WORKLET_PROCESSOR_NAME}', TuneDeskPCMCaptureProcessor);
`

export interface MicRecorderOptions {
  onChunk: (pcmBase64: string) => void | Promise<void>
  onLevel: (level: number) => void
  onError: (message: string) => void
  isWindows?: boolean
}

export interface MicRecorder {
  start: () => Promise<void>
  stop: () => Promise<void>
  isActive: () => boolean
}

/**
 * 将浏览器 getUserMedia 错误转为中文可读指引。
 */
export function translateMicError(err: unknown, isWindows: boolean): string {
  const name =
    err && typeof err === 'object' && 'name' in err ? String((err as { name?: unknown }).name) : ''
  const msg =
    err && typeof err === 'object' && 'message' in err
      ? String((err as { message?: unknown }).message)
      : String(err ?? '')

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return isWindows
      ? '麦克风权限被拒绝：请打开「Windows 设置 → 隐私和安全性 → 麦克风」，开启「允许桌面应用访问麦克风」后重试。'
      : '麦克风权限被拒绝：请打开「系统设置 → 隐私与安全性 → 麦克风」，勾选允许 TuneDesk 访问后重试。'
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return '未检测到可用的麦克风设备，请检查系统音频输入设置后重试。'
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return '无法打开麦克风（可能正被其他应用占用或驱动异常），请关闭占用程序后重试。'
  }
  if (name === 'SecurityError') {
    return '当前页面环境不允许调用麦克风接口，请通过正式应用窗口（.app / .exe）启动后重试。'
  }
  return msg ? `麦克风启动失败：${msg}` : '麦克风启动失败，请检查权限与设备状态。'
}

export function createMicRecorder(opts: MicRecorderOptions): MicRecorder {
  const isWindows = Boolean(opts.isWindows)
  let active = false
  let stopping = false
  let stream: MediaStream | null = null
  let audioCtx: AudioContext | null = null
  let sourceNode: MediaStreamAudioSourceNode | null = null
  let workletNode: AudioWorkletNode | null = null
  let processorNode: ScriptProcessorNode | null = null
  let silentGain: GainNode | null = null
  let chunker = createPCMChunker(CHUNK_SAMPLES)
  let pushChain: Promise<void> = Promise.resolve()
  let onEndedHandler: (() => void) | null = null

  function enqueueChunk(samples16k: Float32Array): void {
    if (samples16k.length === 0) return
    opts.onLevel(calcRMS(samples16k))
    const b64 = bytesToBase64(float32ToPCM16Bytes(samples16k))
    pushChain = pushChain
      .then(() => opts.onChunk(b64))
      .catch((err) => {
        if (!stopping) {
          opts.onError(err instanceof Error ? err.message : '推送音频分片失败。')
        }
      })
  }

  function handleFloat32Frame(frame: Float32Array, inputRate: number): void {
    if (!active || stopping) return
    const resampled = resampleTo16k(frame, inputRate)
    const chunks = chunker.push(resampled)
    for (const c of chunks) {
      enqueueChunk(c)
    }
  }

  function releaseGraph(): void {
    try {
      if (workletNode) {
        workletNode.port.onmessage = null
        workletNode.disconnect()
      }
    } catch {
      // 忽略断开异常
    }
    try {
      if (processorNode) {
        processorNode.onaudioprocess = null
        processorNode.disconnect()
      }
    } catch {
      // 忽略断开异常
    }
    try {
      silentGain?.disconnect()
    } catch {
      // 忽略断开异常
    }
    try {
      sourceNode?.disconnect()
    } catch {
      // 忽略断开异常
    }
    workletNode = null
    processorNode = null
    silentGain = null
    sourceNode = null
  }

  function releaseMedia(): void {
    if (stream) {
      for (const track of stream.getTracks()) {
        if (onEndedHandler) {
          track.removeEventListener('ended', onEndedHandler)
        }
        try {
          track.stop()
        } catch {
          // 忽略音轨停止异常
        }
      }
    }
    onEndedHandler = null
    stream = null
    if (audioCtx) {
      const ctxToClose = audioCtx
      audioCtx = null
      void ctxToClose.close().catch(() => {
        // 忽略关闭异常
      })
    }
  }

  async function start(): Promise<void> {
    if (active) return
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('当前环境不支持麦克风采集接口（navigator.mediaDevices.getUserMedia 不可用）。')
    }

    stopping = false
    chunker = createPCMChunker(CHUNK_SAMPLES)
    pushChain = Promise.resolve()

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })
    } catch (err) {
      throw new Error(translateMicError(err, isWindows))
    }

    try {
      const AudioCtxCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      if (!AudioCtxCtor) {
        throw new Error('当前环境不支持 Web Audio API。')
      }
      audioCtx = new AudioCtxCtor()
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume()
      }
      sourceNode = audioCtx.createMediaStreamSource(stream)
      silentGain = audioCtx.createGain()
      silentGain.gain.value = 0
      const inputRate = audioCtx.sampleRate

      let workletOK = false
      if (typeof AudioWorkletNode === 'function' && audioCtx.audioWorklet) {
        const blobURL = URL.createObjectURL(
          new Blob([WORKLET_CODE], { type: 'application/javascript' }),
        )
        try {
          await audioCtx.audioWorklet.addModule(blobURL)
          const node = new AudioWorkletNode(audioCtx, WORKLET_PROCESSOR_NAME)
          node.port.onmessage = (event: MessageEvent<Float32Array>) => {
            if (event.data instanceof Float32Array) {
              handleFloat32Frame(event.data, inputRate)
            }
          }
          sourceNode.connect(node)
          node.connect(silentGain)
          silentGain.connect(audioCtx.destination)
          workletNode = node
          workletOK = true
        } catch {
          workletOK = false
        } finally {
          URL.revokeObjectURL(blobURL)
        }
      }

      if (!workletOK) {
        const proc = audioCtx.createScriptProcessor(CHUNK_SAMPLES, 1, 1)
        proc.onaudioprocess = (ev: AudioProcessingEvent) => {
          const input = ev.inputBuffer.getChannelData(0)
          handleFloat32Frame(new Float32Array(input), inputRate)
        }
        sourceNode.connect(proc)
        proc.connect(silentGain)
        silentGain.connect(audioCtx.destination)
        processorNode = proc
      }

      onEndedHandler = () => {
        if (!active || stopping) return
        opts.onError('麦克风已断开连接，已自动停止采集。')
        void stop()
      }
      for (const track of stream.getTracks()) {
        track.addEventListener('ended', onEndedHandler)
      }
      active = true
    } catch (err) {
      releaseGraph()
      releaseMedia()
      throw new Error(translateMicError(err, isWindows))
    }
  }

  async function stop(): Promise<void> {
    if (!active && !stream && !audioCtx) return
    stopping = true
    active = false
    releaseGraph()

    const tail = chunker.flush()
    if (tail && tail.length > 0) {
      enqueueChunk(tail)
    }
    try {
      await pushChain
    } finally {
      releaseMedia()
      opts.onLevel(0)
      stopping = false
    }
  }

  return {
    start,
    stop,
    isActive: () => active,
  }
}
