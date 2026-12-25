import { defineStore } from 'pinia'
import { ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type ASREventPayload,
  type ASRRequest,
  type ASRResult,
  type ASRSegment,
  type TTSRequest,
  type TTSResult,
  type TTSVoice,
} from '@/lib/wails'

const DEFAULT_VOICES: TTSVoice[] = [
  { id: 'zf_xiaobei', label: '晓贝（中文女声）', lang: 'z' },
  { id: 'zf_xiaoni', label: '晓妮（中文女声）', lang: 'z' },
  { id: 'zm_yunjian', label: '云健（中文男声）', lang: 'z' },
  { id: 'zm_yunxi', label: '云希（中文男声）', lang: 'z' },
  { id: 'af_heart', label: 'Heart（美式女声）', lang: 'a' },
  { id: 'am_adam', label: 'Adam（美式男声）', lang: 'a' },
  { id: 'bf_emma', label: 'Emma（英式女声）', lang: 'b' },
  { id: 'bm_george', label: 'George（英式男声）', lang: 'b' },
]

export const useVoiceStore = defineStore('voice', () => {
  // ASR 状态
  const asrRunning = ref(false)
  const asrProgress = ref('')
  const asrWarning = ref('')
  const asrSegments = ref<ASRSegment[]>([])
  const asrResult = ref<ASRResult | null>(null)
  const asrHasTimestamps = ref(true)
  const asrError = ref<FrontendError | null>(null)

  // TTS 状态
  const voices = ref<TTSVoice[]>(DEFAULT_VOICES)
  const ttsRunning = ref(false)
  const ttsResult = ref<TTSResult | null>(null)
  const ttsWarning = ref('')
  const ttsError = ref<FrontendError | null>(null)

  let unsubASR: (() => void) | null = null

  function init(): void {
    if (!unsubASR) {
      unsubASR = onEvent<ASREventPayload>(EVENTS.MEDIA_ASR_EVENT, (ev) => {
        if (!ev) return
        if (ev.event === 'progress') {
          asrProgress.value = ev.message || ''
        } else if (ev.event === 'warning') {
          asrWarning.value = ev.message || ''
        } else if (ev.event === 'segment') {
          asrSegments.value = [
            ...asrSegments.value,
            {
              start: typeof ev.start === 'number' ? ev.start : 0,
              end: typeof ev.end === 'number' ? ev.end : 0,
              text: ev.text || '',
            },
          ]
        }
      })
    }
    if (isWailsAvailable()) {
      void loadVoices()
    }
  }

  function dispose(): void {
    if (unsubASR) {
      unsubASR()
      unsubASR = null
    }
  }

  async function loadVoices(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      const list = await wailsApi.media.listVoices()
      if (Array.isArray(list) && list.length > 0) {
        voices.value = list
      }
    } catch {
      // 回退默认内置音色列表
    }
  }

  async function transcribe(req: ASRRequest): Promise<ASRResult | null> {
    asrRunning.value = true
    asrError.value = null
    asrWarning.value = ''
    asrProgress.value = '正在准备转写任务...'
    asrSegments.value = []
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
    asrProgress,
    asrWarning,
    asrSegments,
    asrResult,
    asrHasTimestamps,
    asrError,
    voices,
    ttsRunning,
    ttsResult,
    ttsWarning,
    ttsError,
    init,
    dispose,
    loadVoices,
    transcribe,
    stopASR,
    synthesize,
    stopTTS,
    saveTTSAudio,
  }
})
