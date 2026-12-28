import { defineStore } from 'pinia'
import { ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  onEvent,
  parseAppError,
  wailsApi,
  type ASREventPayload,
  type ASRRequest,
  type ASRResult,
  type ASRSegment,
  type ASRStreamRequest,
  type TTSRequest,
  type TTSResult,
} from '@/lib/wails'

export type ASRStreamState = 'idle' | 'loading' | 'listening' | 'stopping'

export const useVoiceStore = defineStore('voice', () => {
  // ASR 状态
  const asrRunning = ref(false)
  const asrStreamState = ref<ASRStreamState>('idle')
  const asrProgress = ref('')
  const asrWarning = ref('')
  const asrSegments = ref<ASRSegment[]>([])
  const asrPartialText = ref('')
  const asrMicLevel = ref(0)
  const asrResult = ref<ASRResult | null>(null)
  const asrHasTimestamps = ref(true)
  const asrError = ref<FrontendError | null>(null)

  // TTS 状态
  const ttsRunning = ref(false)
  const ttsResult = ref<TTSResult | null>(null)
  const ttsWarning = ref('')
  const ttsError = ref<FrontendError | null>(null)

  let unsubASR: (() => void) | null = null
  let streamCanceledByUser = false
  let streamSeq = 0
  let activeStreamSeq = 0

  function resetStreamState(): void {
    asrStreamState.value = 'idle'
    asrRunning.value = false
    asrPartialText.value = ''
    asrMicLevel.value = 0
    asrProgress.value = ''
  }

  function init(): void {
    if (!unsubASR) {
      unsubASR = onEvent<ASREventPayload>(EVENTS.MEDIA_ASR_EVENT, (ev) => {
        if (!ev) return
        if (ev.event === 'ready') {
          if (asrStreamState.value === 'loading' && !streamCanceledByUser) {
            asrStreamState.value = 'listening'
            asrProgress.value = ''
          }
        } else if (ev.event === 'progress') {
          asrProgress.value = ev.message || ''
        } else if (ev.event === 'warning') {
          asrWarning.value = ev.message || ''
        } else if (ev.event === 'partial') {
          if (asrStreamState.value === 'listening' || asrStreamState.value === 'stopping') {
            asrPartialText.value = ev.text || ''
          }
        } else if (ev.event === 'segment') {
          asrPartialText.value = ''
          asrSegments.value = [
            ...asrSegments.value,
            {
              start: typeof ev.start === 'number' ? ev.start : 0,
              end: typeof ev.end === 'number' ? ev.end : 0,
              text: ev.text || '',
            },
          ]
        } else if (ev.event === 'error') {
          if (!streamCanceledByUser && ev.message) {
            asrError.value = new FrontendError({
              code: 'asr_stream_error',
              user_message: ev.message,
              raw_detail: ev.message,
            })
          }
          resetStreamState()
        }
      })
    }
  }

  function dispose(): void {
    if (unsubASR) {
      unsubASR()
      unsubASR = null
    }
  }

  async function transcribe(req: ASRRequest): Promise<ASRResult | null> {
    asrRunning.value = true
    asrError.value = null
    asrWarning.value = ''
    asrProgress.value = '正在准备转写任务...'
    asrSegments.value = []
    asrPartialText.value = ''
    asrResult.value = null
    asrHasTimestamps.value = true
    try {
      const res = await wailsApi.media.transcribe(req)
      asrResult.value = res
      asrHasTimestamps.value = Boolean(res.has_timestamps)
      if (Array.isArray(res.segments) && res.segments.length > 0) {
        asrSegments.value = res.segments
      }
      asrProgress.value = ''
      return res
    } catch (err) {
      const fe = new FrontendError(parseAppError(err))
      if (fe.code !== 'canceled') {
        asrError.value = fe
      }
      asrProgress.value = ''
      return null
    } finally {
      asrRunning.value = false
    }
  }

  async function startASRStream(req: ASRStreamRequest): Promise<boolean> {
    const seq = ++streamSeq
    activeStreamSeq = seq
    streamCanceledByUser = false
    asrRunning.value = true
    asrStreamState.value = 'loading'
    asrError.value = null
    asrWarning.value = ''
    asrProgress.value = '模型加载中，就绪后自动开始收音…'
    asrSegments.value = []
    asrPartialText.value = ''
    asrMicLevel.value = 0
    asrResult.value = null
    asrHasTimestamps.value = true
    try {
      await wailsApi.media.startASRStream(req)
      if (seq !== activeStreamSeq || streamCanceledByUser) {
        try {
          await wailsApi.media.stopASR()
        } catch {
          // 忽略竞态取消异常
        }
        return false
      }
      return true
    } catch (err) {
      if (seq !== activeStreamSeq) return false
      const fe = new FrontendError(parseAppError(err))
      if (!streamCanceledByUser && fe.code !== 'canceled') {
        asrError.value = fe
      }
      resetStreamState()
      return false
    }
  }

  async function pushASRChunk(pcmBase64: string): Promise<void> {
    if (asrStreamState.value !== 'listening') return
    try {
      await wailsApi.media.pushASRChunk(pcmBase64)
    } catch (err) {
      const fe = new FrontendError(parseAppError(err))
      if (fe.code === 'asr_stream_stopping' || fe.code === 'asr_stream_closed') {
        return
      }
      if (!streamCanceledByUser) {
        asrError.value = fe
      }
    }
  }

  async function stopASRStream(): Promise<ASRResult | null> {
    activeStreamSeq = 0
    if (asrStreamState.value === 'idle') return null
    if (asrStreamState.value === 'loading') {
      streamCanceledByUser = true
      asrStreamState.value = 'stopping'
      try {
        await wailsApi.media.stopASR()
      } catch {
        // 忽略加载期取消异常
      } finally {
        resetStreamState()
      }
      return null
    }

    asrStreamState.value = 'stopping'
    asrProgress.value = '正在排空尾句并生成字幕…'
    try {
      const res = await wailsApi.media.stopASRStream()
      asrResult.value = res
      asrHasTimestamps.value = true
      if (Array.isArray(res.segments) && res.segments.length > 0) {
        asrSegments.value = res.segments
      }
      return res
    } catch (err) {
      const fe = new FrontendError(parseAppError(err))
      if (
        !streamCanceledByUser &&
        fe.code !== 'canceled' &&
        fe.code !== 'asr_stream_closed' &&
        fe.code !== 'asr_stream_stopping'
      ) {
        asrError.value = fe
      }
      return null
    } finally {
      resetStreamState()
    }
  }

  async function cancelASRStreamImmediate(): Promise<void> {
    activeStreamSeq = 0
    streamCanceledByUser = true
    try {
      await wailsApi.media.stopASR()
    } catch {
      // 忽略快速取消异常
    } finally {
      resetStreamState()
    }
  }

  async function stopASR(): Promise<void> {
    try {
      await wailsApi.media.stopASR()
    } catch {
      // 忽略停止异常
    }
  }

  async function synthesize(req: TTSRequest): Promise<TTSResult | null> {
    ttsRunning.value = true
    ttsError.value = null
    ttsWarning.value = ''
    try {
      const res = await wailsApi.media.synthesize(req)
      ttsResult.value = res
      ttsWarning.value = res.warning || ''
      return res
    } catch (err) {
      const fe = new FrontendError(parseAppError(err))
      if (fe.code !== 'canceled') {
        ttsError.value = fe
      }
      return null
    } finally {
      ttsRunning.value = false
    }
  }

  async function stopTTS(): Promise<void> {
    try {
      await wailsApi.media.stopTTS()
    } catch {
      // 忽略停止异常
    }
  }

  async function saveTTSAudio(srcPath: string, destPath: string): Promise<boolean> {
    try {
      await wailsApi.media.saveAudio(srcPath, destPath)
      return true
    } catch (err) {
      ttsError.value = new FrontendError(parseAppError(err))
      return false
    }
  }

  return {
    asrRunning,
    asrStreamState,
    asrProgress,
    asrWarning,
    asrSegments,
    asrPartialText,
    asrMicLevel,
    asrResult,
    asrHasTimestamps,
    asrError,
    ttsRunning,
    ttsResult,
    ttsWarning,
    ttsError,
    init,
    dispose,
    transcribe,
    startASRStream,
    pushASRChunk,
    stopASRStream,
    cancelASRStreamImmediate,
    stopASR,
    synthesize,
    stopTTS,
    saveTTSAudio,
  }
})
