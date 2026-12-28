<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  AudioLines,
  Copy,
  Download,
  FileAudio,
  Loader2,
  Mic,
  Play,
  Square,
  Volume2,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import { createMicRecorder } from '@/lib/micRecorder'
import { FrontendError, wailsApi } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useVoiceStore } from '@/stores/voice'

const appStore = useAppStore()
const envStore = useEnvStore()
const modelsStore = useModelsStore()
const voiceStore = useVoiceStore()
const workbench = useWorkbench()

const activeTab = ref<'asr' | 'tts'>('asr')

// ASR 状态
const asrMode = ref<'file' | 'mic'>('file')
const asrEngine = ref<'faster-whisper' | 'qwen3-asr'>('faster-whisper')
const asrModelID = ref('')
const audioPath = ref('')
const asrModel = ref('small')
const asrLanguage = ref('auto')
const asrDevice = ref('cpu')

const showQwenCPULagHint = computed(
  () =>
    asrMode.value === 'mic' &&
    asrEngine.value === 'qwen3-asr' &&
    envStore.qwenAudioProvider.toLowerCase().includes('cpu'),
)

const asrStreamStatusLabel = computed(() => {
  switch (voiceStore.asrStreamState) {
    case 'loading':
      return '模型加载中…'
    case 'listening':
      return '正在聆听'
    case 'stopping':
      return '正在收尾定稿…'
    default:
      return '待机'
  }
})

const stoppingMic = ref(false)

const micRecorder = createMicRecorder({
  isWindows: () => envStore.isTorch,
  onChunk: (pcmBase64) => voiceStore.pushASRChunk(pcmBase64),
  onLevel: (level) => {
    voiceStore.asrMicLevel = level
  },
  onError: (message) => {
    voiceStore.asrError = new FrontendError({
      code: 'mic_error',
      user_message: message,
      raw_detail: message,
    })
    void stopMicASR({ silent: true })
  },
})

// TTS 状态（仅支持本地下载的 Qwen3-TTS 模型）
const ttsModelID = ref('')
const ttsText = ref('你好，欢迎使用 TuneDesk 本地语音合成工作台。')
const qwenTTSLang = ref('Chinese')
const qwenTTSSpeaker = ref('Vivian')
const qwenTTSInstruct = ref('')
const qwenTTSRefAudio = ref('')
const qwenTTSRefText = ref('')
const qwenTTSDevice = ref('auto')

const FALLBACK_QWEN_SPEAKERS = ['Vivian', 'Serena', 'Ryan']

const selectedASRModel = computed(
  () => modelsStore.asrModels.find((m) => m.id === asrModelID.value) ?? null,
)
const selectedTTSModel = computed(
  () => modelsStore.ttsModels.find((m) => m.id === ttsModelID.value) ?? null,
)

const qwenTTSSpeakerOptions = computed(() => {
  const fromCfg = selectedTTSModel.value?.tts_speakers
  if (Array.isArray(fromCfg) && fromCfg.length > 0) return fromCfg
  return FALLBACK_QWEN_SPEAKERS
})

const asrIsMLXOnWindows = computed(
  () => asrEngine.value === 'qwen3-asr' && envStore.isTorch && selectedASRModel.value?.format === 'mlx',
)
const ttsIsMLXOnWindows = computed(
  () => envStore.isTorch && selectedTTSModel.value?.format === 'mlx',
)

const asrRequiredEnv = computed<'mlx-audio' | 'qwen-audio' | 'none'>(() => {
  if (asrEngine.value !== 'qwen3-asr' || !selectedASRModel.value) return 'none'
  if (selectedASRModel.value.format === 'mlx') return 'mlx-audio'
  return 'qwen-audio'
})

const ttsRequiredEnv = computed<'mlx-audio' | 'qwen-audio' | 'none'>(() => {
  if (!selectedTTSModel.value) return 'none'
  if (selectedTTSModel.value.format === 'mlx') return 'mlx-audio'
  return 'qwen-audio'
})

const asrQwenEnvReady = computed(() => {
  if (asrEngine.value !== 'qwen3-asr') return envStore.asrReady
  if (!selectedASRModel.value || asrIsMLXOnWindows.value) return false
  if (asrRequiredEnv.value === 'mlx-audio') return envStore.mlxAudioReady
  return envStore.qwenAudioReady
})

const ttsQwenEnvReady = computed(() => {
  if (!selectedTTSModel.value || ttsIsMLXOnWindows.value) return false
  if (ttsRequiredEnv.value === 'mlx-audio') return envStore.mlxAudioReady
  return envStore.qwenAudioReady
})

const canStartTTS = computed(() => {
  if (!ttsText.value.trim()) return false
  if (!selectedTTSModel.value || !ttsQwenEnvReady.value) return false
  const variant = selectedTTSModel.value.tts_model_type
  if (variant === 'custom_voice') return Boolean(qwenTTSSpeaker.value.trim())
  if (variant === 'voice_design') return Boolean(qwenTTSInstruct.value.trim())
  if (variant === 'base') return Boolean(qwenTTSRefAudio.value.trim())
  return false
})

const asrFullText = computed(() => {
  if (voiceStore.asrResult?.text) return voiceStore.asrResult.text
  return voiceStore.asrSegments.map((s) => s.text).join(' ').trim()
})

const canExportSRT = computed(() =>
  Boolean(voiceStore.asrResult?.srt) && voiceStore.asrHasTimestamps,
)

watch(
  () => modelsStore.asrModels,
  (list) => {
    if (!asrModelID.value && list.length > 0) {
      asrModelID.value = list[0].id
    } else if (asrModelID.value && !list.some((m) => m.id === asrModelID.value)) {
      asrModelID.value = list[0]?.id || ''
    }
  },
  { immediate: true },
)

watch(
  () => modelsStore.ttsModels,
  (list) => {
    if (!ttsModelID.value && list.length > 0) {
      ttsModelID.value = list[0].id
    } else if (ttsModelID.value && !list.some((m) => m.id === ttsModelID.value)) {
      ttsModelID.value = list[0]?.id || ''
    }
  },
  { immediate: true },
)

watch(selectedTTSModel, (m) => {
  const speakers = m?.tts_speakers
  if (Array.isArray(speakers) && speakers.length > 0 && !speakers.includes(qwenTTSSpeaker.value)) {
    qwenTTSSpeaker.value = speakers[0]
  }
})

watch(asrEngine, (eng) => {
  if (eng === 'qwen3-asr') {
    asrDevice.value = 'auto'
    asrLanguage.value = 'auto'
  } else {
    asrDevice.value = 'cpu'
  }
})

function formatTS(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const m = Math.floor(s / 60)
  const rem = s % 60
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
}

function ttsVariantLabel(variant: string): string {
  switch (variant) {
    case 'custom_voice':
      return 'CustomVoice（预设音色）'
    case 'voice_design':
      return 'VoiceDesign（文字描述音色）'
    case 'base':
      return 'Base（参考音频克隆）'
    default:
      return variant || '未知变体'
  }
}

async function handleInstallASR(): Promise<void> {
  const ok = await envStore.installASR(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) workbench.notify('语音识别环境（asr-venv）安装完成', 'ok')
}

async function handleInstallMLXAudio(): Promise<void> {
  const ok = await envStore.installMLXAudio(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) workbench.notify('Qwen MLX 语音环境（mlx-audio-venv）安装完成', 'ok')
}

async function handleInstallQwenAudio(): Promise<void> {
  const ok = await envStore.installQwenAudio(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) workbench.notify('Qwen 语音环境（qwen-audio-venv）安装/重装完成', 'ok')
}

async function pickAudio(): Promise<void> {
  try {
    const selected = await wailsApi.dialog.pickAudioFile()
    if (selected) audioPath.value = selected
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择音频文件失败', 'err')
  }
}

async function pickRefAudio(): Promise<void> {
  try {
    const selected = await wailsApi.dialog.pickAudioFile()
    if (selected) qwenTTSRefAudio.value = selected
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择参考音频失败', 'err')
  }
}

async function startASR(): Promise<void> {
  if (!audioPath.value.trim()) {
    workbench.notify('请先选择本地音频文件', 'warn')
    return
  }
  if (asrEngine.value === 'qwen3-asr' && !asrModelID.value) {
    workbench.notify('请先选择本地 Qwen3-ASR 模型', 'warn')
    return
  }
  const res = await voiceStore.transcribe({
    audio_path: audioPath.value.trim(),
    model: asrModel.value,
    language: asrLanguage.value,
    device: asrEngine.value === 'qwen3-asr' && selectedASRModel.value?.format === 'mlx' ? 'auto' : asrDevice.value,
    engine: asrEngine.value,
    model_id: asrEngine.value === 'qwen3-asr' ? asrModelID.value : undefined,
  })
  if (res) {
    workbench.notify(
      res.has_timestamps ? `转写完成（共 ${res.segments.length} 段）` : '转写完成（当前结果不含时间戳）',
      'ok',
    )
  }
}

async function startMicASR(): Promise<void> {
  if (asrEngine.value === 'qwen3-asr' && !asrModelID.value) {
    workbench.notify('请先选择本地 Qwen3-ASR 模型', 'warn')
    return
  }
  await voiceStore.startASRStream({
    engine: asrEngine.value,
    model: asrModel.value,
    model_id: asrEngine.value === 'qwen3-asr' ? asrModelID.value : undefined,
    language: asrLanguage.value,
    device: asrEngine.value === 'qwen3-asr' && selectedASRModel.value?.format === 'mlx' ? 'auto' : asrDevice.value,
  })
}

async function stopMicASR(opts?: { silent?: boolean }): Promise<void> {
  if (stoppingMic.value) return
  stoppingMic.value = true
  try {
    const wasActive = voiceStore.asrStreamState === 'listening' || voiceStore.asrStreamState === 'stopping'
    await micRecorder.stop()
    const res = await voiceStore.stopASRStream()
    if (res && wasActive && !opts?.silent) {
      workbench.notify(`实时转写已定稿（共 ${res.segments.length} 段）`, 'ok')
    }
  } finally {
    stoppingMic.value = false
  }
}

watch(
  () => voiceStore.asrStreamState,
  (state) => {
    if (state === 'listening' && !micRecorder.isActive()) {
      void micRecorder.start().catch((err) => {
        const msg = err instanceof Error ? err.message : '麦克风启动失败，请检查权限与设备状态。'
        voiceStore.asrError = new FrontendError({
          code: 'mic_permission',
          user_message: msg,
          raw_detail: msg,
        })
        void stopMicASR({ silent: true })
      })
    } else if (state === 'idle' && micRecorder.isActive()) {
      void micRecorder.stop()
    }
  },
)

watch(asrMode, (mode, prev) => {
  if (prev === 'mic' && mode !== 'mic' && voiceStore.asrStreamState !== 'idle') {
    void stopMicASR()
  }
})

watch(activeTab, (tab, prev) => {
  if (prev === 'asr' && tab !== 'asr' && voiceStore.asrStreamState !== 'idle') {
    void stopMicASR()
  }
})

async function copyText(content: string, label: string): Promise<void> {
  if (!content) return
  try {
    await navigator.clipboard.writeText(content)
    workbench.notify(`已复制${label}`, 'ok')
  } catch {
    workbench.notify(`复制${label}失败，请手动选中复制`, 'err')
  }
}

async function exportTranscript(content: string, ext: 'txt' | 'srt'): Promise<void> {
  if (!content) return
  try {
    const dest = await wailsApi.dialog.saveFile(
      ext === 'srt' ? '导出 SRT 字幕' : '导出 TXT 文本',
      `transcript-${Date.now()}.${ext}`,
      [`*.${ext}`],
    )
    if (!dest) return
    await wailsApi.media.saveText(dest, content)
    workbench.notify(`已导出 ${ext.toUpperCase()} 文件`, 'ok')
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : `导出 ${ext.toUpperCase()} 失败`, 'err')
  }
}

async function startTTS(): Promise<void> {
  if (!ttsText.value.trim()) {
    workbench.notify('请输入要合成的文本内容', 'warn')
    return
  }
  if (!selectedTTSModel.value) {
    workbench.notify('请先在「模型下载与库」下载并选择本地 Qwen3-TTS 模型', 'warn')
    return
  }
  const res = await voiceStore.synthesize({
    text: ttsText.value.trim(),
    voice: qwenTTSSpeaker.value.trim(),
    lang: qwenTTSLang.value,
    speed: 1.0,
    engine: 'qwen3-tts',
    model_id: ttsModelID.value,
    instruct: qwenTTSInstruct.value.trim(),
    ref_audio_path: qwenTTSRefAudio.value.trim(),
    ref_text: qwenTTSRefText.value.trim(),
    device: selectedTTSModel.value.format === 'mlx' ? 'auto' : qwenTTSDevice.value,
  })
  if (res) workbench.notify(`语音合成完成（${res.duration_sec.toFixed(1)} 秒）`, 'ok')
}

async function saveWAV(): Promise<void> {
  const src = voiceStore.ttsResult?.output_path
  if (!src) return
  try {
    const dest = await wailsApi.dialog.saveFile(
      '保存合成音频 (WAV)',
      `tunedesk-tts-${Date.now()}.wav`,
      ['*.wav'],
    )
    if (!dest) return
    const ok = await voiceStore.saveTTSAudio(src, dest)
    if (ok) workbench.notify('已保存 WAV 音频文件', 'ok')
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '保存音频失败', 'err')
  }
}

onMounted(() => {
  voiceStore.init()
  void modelsStore.scanAndList()
})

onUnmounted(() => {
  void micRecorder.stop()
  if (voiceStore.asrStreamState !== 'idle') {
    void voiceStore.cancelASRStreamImmediate()
  }
  voiceStore.dispose()
})
</script>

<template>
  <div class="voice-page">
    <div class="voice-tabs">
      <button
        type="button"
        class="tab-btn"
        :class="{ active: activeTab === 'asr' }"
        @click="activeTab = 'asr'"
      >
        <Mic :size="14" />
        <span>语音转文字（ASR）</span>
      </button>
      <button
        type="button"
        class="tab-btn"
        :class="{ active: activeTab === 'tts' }"
        @click="activeTab = 'tts'"
      >
        <Volume2 :size="14" />
        <span>文字转语音（TTS）</span>
      </button>
    </div>

    <!-- Tab 1: ASR 语音转文字 -->
    <template v-if="activeTab === 'asr'">
      <section v-if="asrEngine === 'faster-whisper' && !envStore.asrReady" class="banner banner-warn">
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>尚未安装语音识别环境（asr-venv）</strong>
          <span>将使用独立虚拟环境安装 <code>faster-whisper</code>，不会影响主训练与推理环境。</span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingASR"
          @click="handleInstallASR"
        >
          <Loader2 v-if="envStore.installingASR" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>{{ envStore.installingASR ? '安装中…' : '一键安装 asr-venv' }}</span>
        </button>
      </section>

      <section v-if="asrIsMLXOnWindows" class="banner banner-warn">
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>当前模型为 MLX 量化格式，不支持 Windows 运行</strong>
          <span>请在「模型库」下载官方 <code>Qwen/Qwen3-ASR-*</code> 仓库。</span>
        </div>
      </section>

      <section
        v-else-if="asrRequiredEnv === 'mlx-audio' && !envStore.mlxAudioReady"
        class="banner banner-warn"
      >
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>尚未安装 Qwen MLX 语音环境（mlx-audio-venv）</strong>
          <span>将在独立虚拟环境中安装 <code>mlx-audio</code>、<code>soundfile</code> 与 <code>av</code>，走 Metal 加速。</span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingMLXAudio"
          @click="handleInstallMLXAudio"
        >
          <Loader2 v-if="envStore.installingMLXAudio" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>{{ envStore.installingMLXAudio ? '安装中…' : '一键安装 mlx-audio-venv' }}</span>
        </button>
      </section>

      <section
        v-else-if="asrRequiredEnv === 'qwen-audio' && (!envStore.qwenAudioReady || envStore.qwenAudioProviderMismatch)"
        class="banner banner-warn"
      >
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>
            {{
              envStore.qwenAudioProviderMismatch
                ? 'Qwen 语音环境后端与当前显卡不匹配'
                : '尚未安装 Qwen 语音环境（qwen-audio-venv）'
            }}
          </strong>
          <span>
            {{
              envStore.isTorch
                ? '独立隔离安装 qwen-asr / qwen-tts / av（检测到 NVIDIA 显卡时自动安装 CUDA 版 torch + torchaudio）。'
                : '用于直接运行官方 HF 权重（建议改下 mlx-community/* 并使用 mlx-audio-venv 获得更快速度）。'
            }}
          </span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingQwenAudio"
          @click="handleInstallQwenAudio"
        >
          <Loader2 v-if="envStore.installingQwenAudio" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>
            {{
              envStore.installingQwenAudio
                ? '安装中…'
                : envStore.qwenAudioProviderMismatch
                  ? '切换重装 qwen-audio-venv'
                  : '一键安装 qwen-audio-venv'
            }}
          </span>
        </button>
      </section>

      <ErrorCard
        v-if="envStore.error"
        :error="envStore.error"
        @dismiss="envStore.clearError()"
      />

      <ErrorCard
        v-if="voiceStore.asrError"
        :error="voiceStore.asrError"
        @dismiss="voiceStore.asrError = null"
      />

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">{{ asrMode === 'mic' ? '实时麦克风转写' : '导入本地音频文件' }}</h3>
            <p class="section-sub">
              {{
                asrMode === 'mic'
                  ? '边说话边出字（纯本地采集与推理，录音不落盘；停顿约 0.9 秒自动定稿）'
                  : '支持 wav / mp3 / m4a / flac / ogg / webm，单文件上限 500 MiB（纯本地推理）'
              }}
            </p>
          </div>
          <div class="btn-group">
            <div class="mode-switch">
              <button
                type="button"
                class="mode-btn"
                :class="{ active: asrMode === 'file' }"
                :disabled="voiceStore.asrRunning"
                @click="asrMode = 'file'"
              >
                文件转写
              </button>
              <button
                type="button"
                class="mode-btn"
                :class="{ active: asrMode === 'mic' }"
                :disabled="voiceStore.asrRunning"
                @click="asrMode = 'mic'"
              >
                实时麦克风
              </button>
            </div>
            <span class="badge" :class="asrQwenEnvReady ? 'badge-ok' : 'badge-neutral'">
              {{
                asrEngine === 'faster-whisper'
                  ? envStore.asrReady
                    ? 'asr-venv 已就绪'
                    : '待安装'
                  : asrRequiredEnv === 'mlx-audio'
                    ? envStore.mlxAudioReady
                      ? 'mlx-audio 已就绪'
                      : '待安装'
                    : asrRequiredEnv === 'qwen-audio'
                      ? envStore.qwenAudioReady
                        ? `qwen-audio 就绪${envStore.qwenAudioProvider ? ` · ${envStore.qwenAudioProvider.toUpperCase()}` : ''}`
                        : '待安装'
                      : '请选择模型'
              }}
            </span>
          </div>
        </div>
        <div class="panel-body form-stack">
          <div v-if="showQwenCPULagHint" class="banner banner-warn">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">
              当前为 CPU 模式，Qwen3-ASR 实时识别可能明显滞后，建议优先选择 faster-whisper tiny / base。
            </div>
          </div>

          <div class="form-grid-2">
            <div class="form-field">
              <label class="field-label">识别引擎</label>
              <select v-model="asrEngine" class="select" :disabled="voiceStore.asrRunning">
                <option value="faster-whisper">faster-whisper（内置规格）</option>
                <option value="qwen3-asr">Qwen3-ASR（本地已下载模型）</option>
              </select>
            </div>
            <div v-if="asrEngine === 'qwen3-asr'" class="form-field">
              <label class="field-label">本地 Qwen3-ASR 模型</label>
              <div class="input-row">
                <select v-model="asrModelID" class="select" :disabled="voiceStore.asrRunning">
                  <option value="" disabled>
                    {{ modelsStore.asrModels.length > 0 ? '请选择本地 ASR 模型' : '暂无已下载的 Qwen3-ASR 模型' }}
                  </option>
                  <option v-for="m in modelsStore.asrModels" :key="m.id" :value="m.id">
                    {{ m.repo_id }}（{{ m.format.toUpperCase() }}）
                  </option>
                </select>
                <button
                  v-if="modelsStore.asrModels.length === 0"
                  type="button"
                  class="btn btn-secondary"
                  @click="appStore.setRoute('models')"
                >
                  前往模型库
                </button>
              </div>
            </div>
          </div>

          <div v-if="asrMode === 'file'" class="input-row">
            <input
              v-model="audioPath"
              type="text"
              class="input font-mono"
              placeholder="点击右侧按钮选择音频文件"
              readonly
            />
            <button type="button" class="btn btn-secondary" @click="pickAudio">
              <FileAudio :size="13" />
              <span>选择音频</span>
            </button>
          </div>

          <div v-else class="mic-panel">
            <div class="mic-status-row">
              <span
                class="badge"
                :class="
                  voiceStore.asrStreamState === 'listening'
                    ? 'badge-ok'
                    : voiceStore.asrStreamState === 'loading' || voiceStore.asrStreamState === 'stopping'
                      ? 'badge-accent'
                      : 'badge-neutral'
                "
              >
                {{ asrStreamStatusLabel }}
              </span>
              <div class="mic-meter" aria-label="麦克风音量电平">
                <div
                  class="mic-meter-fill"
                  :style="{ width: `${Math.min(100, Math.round(voiceStore.asrMicLevel * 300))}%` }"
                />
              </div>
            </div>
          </div>

          <div class="form-grid-3">
            <div v-if="asrEngine === 'faster-whisper'" class="form-field">
              <label class="field-label">Whisper 模型规格</label>
              <select v-model="asrModel" class="select">
                <option value="tiny">tiny（极速轻量）</option>
                <option value="base">base（轻量推荐）</option>
                <option value="small">small（均衡推荐）</option>
                <option value="medium">medium（高精度）</option>
                <option value="large-v3-turbo">large-v3-turbo（最强速度均衡）</option>
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">识别语言</label>
              <select v-model="asrLanguage" class="select">
                <option value="auto">自动检测</option>
                <option value="zh">中文 (zh)</option>
                <option value="en">英文 (en)</option>
                <option value="ja">日语 (ja)</option>
                <option v-if="asrEngine === 'qwen3-asr'" value="yue">粤语 (yue)</option>
                <option v-if="asrEngine === 'qwen3-asr'" value="ko">韩语 (ko)</option>
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">计算设备</label>
              <div
                v-if="asrEngine === 'qwen3-asr' && selectedASRModel?.format === 'mlx'"
                class="input readonly-pill"
              >
                Apple Silicon（Metal）
              </div>
              <select v-else-if="asrEngine === 'qwen3-asr'" v-model="asrDevice" class="select">
                <option value="auto">自动（CUDA / MPS 优先，异常平滑回退 CPU）</option>
                <option value="cpu">CPU（稳定兜底）</option>
              </select>
              <select v-else v-model="asrDevice" class="select">
                <option value="cpu">CPU（int8 · 默认稳定）</option>
                <option value="auto">自动（CUDA 缺库平滑回退 CPU）</option>
                <option v-if="envStore.isTorch" value="cuda">CUDA（需 cudnn/cublas）</option>
              </select>
            </div>
          </div>

          <div class="action-row">
            <template v-if="asrMode === 'file'">
              <button
                v-if="!voiceStore.asrRunning"
                type="button"
                class="btn btn-primary"
                :disabled="!asrQwenEnvReady || !audioPath || (asrEngine === 'qwen3-asr' && !asrModelID)"
                @click="startASR"
              >
                <Play :size="13" />
                <span>开始转写</span>
              </button>
              <button
                v-else
                type="button"
                class="btn btn-danger"
                @click="voiceStore.stopASR()"
              >
                <Square :size="13" />
                <span>停止转写</span>
              </button>
            </template>
            <template v-else>
              <button
                v-if="voiceStore.asrStreamState === 'idle'"
                type="button"
                class="btn btn-primary"
                :disabled="!asrQwenEnvReady || (asrEngine === 'qwen3-asr' && !asrModelID)"
                @click="startMicASR"
              >
                <Mic :size="13" />
                <span>开始说话</span>
              </button>
              <button
                v-else
                type="button"
                class="btn btn-danger"
                :disabled="stoppingMic || voiceStore.asrStreamState === 'stopping'"
                @click="stopMicASR()"
              >
                <Square :size="13" />
                <span>{{ voiceStore.asrStreamState === 'loading' ? '取消加载' : '停止并定稿' }}</span>
              </button>
            </template>
            <span v-if="voiceStore.asrProgress" class="progress-hint">
              <Loader2 v-if="voiceStore.asrRunning" :size="12" class="spin" />
              <span>{{ voiceStore.asrProgress }}</span>
            </span>
          </div>

          <div v-if="voiceStore.asrWarning" class="banner banner-warn">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">{{ voiceStore.asrWarning }}</div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">转写结果与时间轴</h3>
            <p class="section-sub">
              {{
                voiceStore.asrResult
                  ? `语言：${voiceStore.asrResult.language || '未知'} · 设备：${voiceStore.asrResult.device_used}${voiceStore.asrHasTimestamps ? ` · 时长：${voiceStore.asrResult.duration_sec.toFixed(1)}s` : ' · 无时间戳'}`
                  : `实时接收分段输出（已生成 ${voiceStore.asrSegments.length} 段）`
              }}
            </p>
          </div>
          <div class="btn-group">
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              :disabled="!asrFullText"
              @click="copyText(asrFullText, '纯文本')"
            >
              <Copy :size="12" />
              <span>复制文本</span>
            </button>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              :disabled="!asrFullText"
              @click="exportTranscript(asrFullText, 'txt')"
            >
              <Download :size="12" />
              <span>导出 TXT</span>
            </button>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              :disabled="!canExportSRT"
              :title="
                voiceStore.asrResult && !voiceStore.asrHasTimestamps
                  ? '当前 Qwen3-ASR 引擎未返回精确时间戳，暂仅支持复制/导出 TXT'
                  : undefined
              "
              @click="exportTranscript(voiceStore.asrResult?.srt || '', 'srt')"
            >
              <Download :size="12" />
              <span>导出 SRT</span>
            </button>
          </div>
        </div>
        <div class="panel-body">
          <div v-if="voiceStore.asrSegments.length === 0 && !voiceStore.asrPartialText" class="empty-hint">
            {{
              asrMode === 'mic'
                ? '点击「开始说话」并在提示「正在聆听」后对着麦克风讲话，文字将实时出现。'
                : '尚未产生转写结果，选择音频并点击「开始转写」后将实时展示分段字幕。'
            }}
          </div>
          <div v-else class="segment-list">
            <div v-for="(seg, idx) in voiceStore.asrSegments" :key="idx" class="segment-row">
              <span v-if="voiceStore.asrHasTimestamps" class="seg-time font-mono tabular-nums">
                {{ formatTS(seg.start) }} - {{ formatTS(seg.end) }}
              </span>
              <span class="seg-text">{{ seg.text }}</span>
            </div>
            <div v-if="voiceStore.asrPartialText" class="segment-row segment-draft">
              <span class="badge badge-neutral">识别中</span>
              <span class="seg-text">{{ voiceStore.asrPartialText }}</span>
            </div>
          </div>
        </div>
      </section>
    </template>

    <!-- Tab 2: TTS 文字转语音（仅本地 Qwen3-TTS） -->
    <template v-else>
      <section v-if="ttsIsMLXOnWindows" class="banner banner-warn">
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>当前模型为 MLX 量化格式，不支持 Windows 运行</strong>
          <span>请在「模型库」下载官方 <code>Qwen/Qwen3-TTS-*</code> 仓库。</span>
        </div>
      </section>

      <section
        v-else-if="ttsRequiredEnv === 'mlx-audio' && !envStore.mlxAudioReady"
        class="banner banner-warn"
      >
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>尚未安装 Qwen MLX 语音环境（mlx-audio-venv）</strong>
          <span>将在独立虚拟环境中安装 <code>mlx-audio</code>、<code>soundfile</code> 与 <code>av</code>，走 Metal 加速。</span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingMLXAudio"
          @click="handleInstallMLXAudio"
        >
          <Loader2 v-if="envStore.installingMLXAudio" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>{{ envStore.installingMLXAudio ? '安装中…' : '一键安装 mlx-audio-venv' }}</span>
        </button>
      </section>

      <section
        v-else-if="ttsRequiredEnv === 'qwen-audio' && (!envStore.qwenAudioReady || envStore.qwenAudioProviderMismatch)"
        class="banner banner-warn"
      >
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>
            {{
              envStore.qwenAudioProviderMismatch
                ? 'Qwen 语音环境后端与当前显卡不匹配'
                : '尚未安装 Qwen 语音环境（qwen-audio-venv）'
            }}
          </strong>
          <span>
            {{
              envStore.isTorch
                ? '独立隔离安装 qwen-asr / qwen-tts / av（检测到 NVIDIA 显卡时自动安装 CUDA 版 torch + torchaudio）。'
                : '用于直接运行官方 HF 权重（建议改下 mlx-community/* 并使用 mlx-audio-venv，Metal 速度更快）。'
            }}
          </span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingQwenAudio"
          @click="handleInstallQwenAudio"
        >
          <Loader2 v-if="envStore.installingQwenAudio" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>
            {{
              envStore.installingQwenAudio
                ? '安装中…'
                : envStore.qwenAudioProviderMismatch
                  ? '切换重装 qwen-audio-venv'
                  : '一键安装 qwen-audio-venv'
            }}
          </span>
        </button>
      </section>

      <ErrorCard
        v-if="envStore.error"
        :error="envStore.error"
        @dismiss="envStore.clearError()"
      />

      <ErrorCard
        v-if="voiceStore.ttsError"
        :error="voiceStore.ttsError"
        @dismiss="voiceStore.ttsError = null"
      />

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">Qwen3-TTS 本地文字转语音</h3>
            <p class="section-sub">
              使用本地下载的 Qwen3-TTS 模型，按模型变体自动适配预设音色 / 文字描述音色 / 参考音频克隆
            </p>
          </div>
          <div class="btn-group">
            <span class="badge" :class="ttsQwenEnvReady ? 'badge-ok' : 'badge-neutral'">
              {{
                ttsRequiredEnv === 'mlx-audio'
                  ? envStore.mlxAudioReady
                    ? 'mlx-audio 已就绪'
                    : '待安装'
                  : ttsRequiredEnv === 'qwen-audio'
                    ? envStore.qwenAudioReady
                      ? `qwen-audio 就绪${envStore.qwenAudioProvider ? ` · ${envStore.qwenAudioProvider.toUpperCase()}` : ''}`
                      : '待安装'
                    : '待下载模型'
              }}
            </span>
            <span
              v-if="selectedTTSModel?.tts_model_type"
              class="badge badge-accent"
            >
              {{ ttsVariantLabel(selectedTTSModel.tts_model_type) }}
            </span>
          </div>
        </div>
        <div class="panel-body form-stack">
          <div v-if="modelsStore.ttsModels.length === 0" class="tts-empty-card">
            <div class="tts-empty-body">
              <strong class="tts-empty-title">尚未检测到本地 Qwen3-TTS 模型</strong>
              <p class="tts-empty-desc">
                TTS 已切换为纯本地 Qwen3-TTS 推理（不再依赖内置 Kokoro 或系统 espeak-ng）。推荐优先下载
                <code>CustomVoice</code> 变体（如 <code>Qwen3-TTS-12Hz-0.6B-CustomVoice</code>），无需参考音频即可直接合成：
              </p>
              <ul class="tts-empty-list">
                <li v-if="!envStore.isTorch">
                  macOS 推荐下载 <code>mlx-community/*</code> 的 CustomVoice 量化版（搭配 <code>mlx-audio-venv</code>，Metal 加速）
                </li>
                <li v-else>
                  Windows 推荐下载官方 HF 权重 <code>Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice</code>（搭配 <code>qwen-audio-venv</code>）
                </li>
              </ul>
            </div>
            <button
              type="button"
              class="btn btn-primary btn-sm"
              @click="appStore.setRoute('models')"
            >
              <Download :size="13" />
              <span>前往模型下载与库</span>
            </button>
          </div>

          <div class="form-field">
            <label class="field-label">本地 Qwen3-TTS 模型</label>
            <select v-model="ttsModelID" class="select" :disabled="modelsStore.ttsModels.length === 0">
              <option value="" disabled>
                {{ modelsStore.ttsModels.length > 0 ? '请选择本地 TTS 模型' : '暂无已下载的 Qwen3-TTS 模型' }}
              </option>
              <option v-for="m in modelsStore.ttsModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}（{{ m.format.toUpperCase() }}<template v-if="m.tts_model_type"> · {{ m.tts_model_type }}</template>）
              </option>
            </select>
          </div>

          <div class="form-field">
            <label class="field-label">
              <span>待合成文本</span>
              <span class="field-hint tabular-nums">{{ ttsText.length }} / 5000</span>
            </label>
            <textarea
              v-model="ttsText"
              rows="5"
              maxlength="5000"
              class="textarea"
              placeholder="输入要合成为语音的中文或英文文本…"
            />
          </div>

          <!-- Qwen3-TTS 参数 -->
          <template v-if="selectedTTSModel">
            <div class="form-grid-2">
              <div class="form-field">
                <label class="field-label">合成语言</label>
                <select v-model="qwenTTSLang" class="select">
                  <option value="Chinese">中文 (Chinese)</option>
                  <option value="English">英文 (English)</option>
                  <option value="Cantonese">粤语 (Cantonese)</option>
                  <option value="Japanese">日语 (Japanese)</option>
                  <option value="Korean">韩语 (Korean)</option>
                  <option value="Auto">自动识别 (Auto)</option>
                </select>
              </div>
              <div class="form-field">
                <label class="field-label">计算设备</label>
                <div v-if="selectedTTSModel.format === 'mlx'" class="input readonly-pill">
                  Apple Silicon（Metal）
                </div>
                <select v-else v-model="qwenTTSDevice" class="select">
                  <option value="auto">自动（CUDA / MPS 优先，异常平滑回退 CPU）</option>
                  <option value="cpu">CPU（稳定兜底）</option>
                </select>
              </div>
            </div>

            <template v-if="selectedTTSModel.tts_model_type === 'custom_voice'">
              <div class="form-grid-2">
                <div class="form-field">
                  <label class="field-label">预设音色（speaker）</label>
                  <input
                    v-model="qwenTTSSpeaker"
                    list="qwen-tts-speakers"
                    type="text"
                    class="input"
                    placeholder="选择或输入音色名（如 Vivian）"
                  />
                  <datalist id="qwen-tts-speakers">
                    <option v-for="sp in qwenTTSSpeakerOptions" :key="sp" :value="sp" />
                  </datalist>
                </div>
                <div class="form-field">
                  <label class="field-label">语气 / 情绪指令（可选）</label>
                  <input
                    v-model="qwenTTSInstruct"
                    type="text"
                    class="input"
                    placeholder="例如：用温暖且略带欢快的语气朗读"
                  />
                </div>
              </div>
            </template>

            <template v-else-if="selectedTTSModel.tts_model_type === 'voice_design'">
              <div class="form-field">
                <label class="field-label">音色描述（instruct · 必填）</label>
                <textarea
                  v-model="qwenTTSInstruct"
                  rows="2"
                  class="textarea"
                  placeholder="例如：沉稳温和的中年男声旁白，语速平缓，吐字清晰"
                />
              </div>
            </template>

            <template v-else-if="selectedTTSModel.tts_model_type === 'base'">
              <div class="form-field">
                <label class="field-label">参考音频（必填 · 上限 50 MiB）</label>
                <div class="input-row">
                  <input
                    v-model="qwenTTSRefAudio"
                    type="text"
                    class="input font-mono"
                    placeholder="选择 3~15 秒清晰人声参考音频"
                    readonly
                  />
                  <button type="button" class="btn btn-secondary" @click="pickRefAudio">
                    <FileAudio :size="13" />
                    <span>选择参考音频</span>
                  </button>
                </div>
              </div>
              <div class="form-field">
                <label class="field-label">
                  <span>参考文本（选填）</span>
                  <span class="field-hint">填写参考音频逐字稿效果更好；留空将使用仅音色向量模式</span>
                </label>
                <textarea
                  v-model="qwenTTSRefText"
                  rows="2"
                  class="textarea"
                  placeholder="输入参考音频中实际说出的文字（可留空）"
                />
              </div>
            </template>

            <div v-else class="banner banner-warn">
              <AlertTriangle :size="14" class="banner-icon" />
              <div class="banner-content">
                无法识别当前模型的 <code>tts_model_type</code>（仅支持 <code>custom_voice</code> / <code>voice_design</code> / <code>base</code>）。
              </div>
            </div>
          </template>

          <div class="action-row">
            <button
              v-if="!voiceStore.ttsRunning"
              type="button"
              class="btn btn-primary"
              :disabled="!canStartTTS"
              @click="startTTS"
            >
              <AudioLines :size="13" />
              <span>生成语音</span>
            </button>
            <button
              v-else
              type="button"
              class="btn btn-danger"
              @click="voiceStore.stopTTS()"
            >
              <Square :size="13" />
              <span>停止合成</span>
            </button>
            <span v-if="voiceStore.ttsRunning" class="progress-hint">
              <Loader2 :size="12" class="spin" />
              <span>正在使用本地 Qwen3-TTS 合成音频…</span>
            </span>
          </div>
        </div>
      </section>

      <section v-if="voiceStore.ttsResult" class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">试听与导出</h3>
            <p class="section-sub tabular-nums">
              采样率 {{ voiceStore.ttsResult.sample_rate }} Hz · 时长 {{ voiceStore.ttsResult.duration_sec.toFixed(2) }} 秒
              <template v-if="voiceStore.ttsResult.device_used">
                · 设备 {{ voiceStore.ttsResult.device_used }}
              </template>
            </p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" @click="saveWAV">
            <Download :size="12" />
            <span>另存为 WAV</span>
          </button>
        </div>
        <div class="panel-body form-stack">
          <div v-if="voiceStore.ttsResult.warning" class="banner banner-warn">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">{{ voiceStore.ttsResult.warning }}</div>
          </div>
          <audio controls :src="voiceStore.ttsResult.audio_data_url" class="audio-player" />
        </div>
      </section>
    </template>
  </div>
</template>

<style scoped>
.voice-page {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.voice-tabs {
  display: inline-flex;
  align-self: flex-start;
  padding: 3px;
  gap: 2px;
  border-radius: var(--radius-panel);
  background: var(--bg-subtle);
  border: 1px solid var(--border-default);
}

.tab-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 30px;
  padding: 0 12px;
  border: 0;
  border-radius: var(--radius-control);
  background: transparent;
  color: var(--text-secondary);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
}

.tab-btn.active {
  background: var(--bg-surface);
  color: var(--text-primary);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.form-grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.form-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}

.readonly-pill {
  display: flex;
  align-items: center;
  color: var(--text-secondary);
  background: var(--bg-subtle);
}

.action-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.btn-group {
  display: flex;
  align-items: center;
  gap: 6px;
}

.progress-hint {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
}

.segment-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 380px;
  overflow-y: auto;
}

.segment-row {
  display: flex;
  gap: 12px;
  padding: 8px 10px;
  border-radius: var(--radius-control);
  background: var(--bg-subtle);
  font-size: 13px;
  line-height: 1.5;
}

.seg-time {
  flex-shrink: 0;
  font-size: 11.5px;
  color: var(--text-secondary);
  padding-top: 2px;
}

.seg-text {
  color: var(--text-primary);
  word-break: break-word;
}

.segment-draft {
  opacity: 0.72;
  border: 1px dashed var(--border-default);
}

.mode-switch {
  display: inline-flex;
  padding: 2px;
  gap: 2px;
  border-radius: var(--radius-control);
  background: var(--bg-subtle);
  border: 1px solid var(--border-default);
}

.mode-btn {
  border: 0;
  background: transparent;
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  padding: 3px 9px;
  border-radius: calc(var(--radius-control) - 2px);
  cursor: pointer;
}

.mode-btn.active {
  background: var(--bg-surface);
  color: var(--text-primary);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.mode-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.mic-panel {
  padding: 10px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-subtle);
  border: 1px solid var(--border-default);
}

.mic-status-row {
  display: flex;
  align-items: center;
  gap: 12px;
}

.mic-meter {
  flex: 1;
  height: 8px;
  border-radius: 999px;
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  overflow: hidden;
}

.mic-meter-fill {
  height: 100%;
  background: var(--accent);
  transition: width 80ms linear;
}

.empty-hint {
  font-size: 12.5px;
  color: var(--text-secondary);
  padding: 16px 0;
  text-align: center;
}

.tts-empty-card {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
  padding: 14px 16px;
  border-radius: var(--radius-panel);
  border: 1px dashed var(--border-default);
  background: var(--bg-subtle);
  flex-wrap: wrap;
}

.tts-empty-body {
  flex: 1;
  min-width: 240px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.tts-empty-title {
  font-size: 13.5px;
  color: var(--text-primary);
}

.tts-empty-desc {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--text-secondary);
}

.tts-empty-list {
  margin: 2px 0 0;
  padding-left: 18px;
  font-size: 12px;
  line-height: 1.6;
  color: var(--text-secondary);
}

.audio-player {
  width: 100%;
}
</style>
