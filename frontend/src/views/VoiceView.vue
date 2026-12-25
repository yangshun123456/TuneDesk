<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import {
  AlertTriangle,
  AudioLines,
  CheckCircle2,
  Copy,
  Download,
  FileAudio,
  Loader2,
  Mic,
  Play,
  RefreshCw,
  Square,
  Volume2,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import { wailsApi } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useVoiceStore } from '@/stores/voice'

const appStore = useAppStore()
const envStore = useEnvStore()
const voiceStore = useVoiceStore()
const workbench = useWorkbench()

const activeTab = ref<'asr' | 'tts'>('asr')

// ASR 状态
const audioPath = ref('')
const asrModel = ref('small')
const asrLanguage = ref('auto')
const asrDevice = ref('cpu')

// TTS 状态
const ttsText = ref('你好，欢迎使用 TuneDesk 本地语音合成工作台。')
const ttsLang = ref<'z' | 'a' | 'b'>('z')
const ttsVoice = ref('zf_xiaobei')
const ttsSpeed = ref(1.0)

const filteredVoices = computed(() =>
  voiceStore.voices.filter((v) => v.lang === ttsLang.value),
)

const espeakGuide = computed(() =>
  envStore.isTorch
    ? '请前往 espeak-ng 官方 GitHub Releases 下载并安装 Windows .msi 安装包，重启应用后再点击「重新检测」。'
    : '请在终端执行 `brew install espeak-ng` 安装后，点击右侧「重新检测」。',
)

const asrFullText = computed(() => {
  if (voiceStore.asrResult?.text) return voiceStore.asrResult.text
  return voiceStore.asrSegments.map((s) => s.text).join(' ').trim()
})

function formatTS(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const m = Math.floor(s / 60)
  const rem = s % 60
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
}

function handleLangChange(): void {
  const first = filteredVoices.value[0]
  if (first) {
    ttsVoice.value = first.id
  }
}

async function handleInstallASR(): Promise<void> {
  const ok = await envStore.installASR(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) workbench.notify('语音识别环境（asr-venv）安装完成', 'ok')
}

async function handleInstallTTS(): Promise<void> {
  const ok = await envStore.installTTS(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) workbench.notify('语音合成环境（tts-venv）安装完成', 'ok')
}

async function pickAudio(): Promise<void> {
  try {
    const selected = await wailsApi.dialog.pickAudioFile()
    if (selected) audioPath.value = selected
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择音频文件失败', 'err')
  }
}

async function startASR(): Promise<void> {
  if (!audioPath.value.trim()) {
    workbench.notify('请先选择本地音频文件', 'warn')
    return
  }
  const res = await voiceStore.transcribe(
    audioPath.value.trim(),
    asrModel.value,
    asrLanguage.value,
    asrDevice.value,
  )
  if (res) workbench.notify(`转写完成（共 ${res.segments.length} 段）`, 'ok')
}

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
  const res = await voiceStore.synthesize(
    ttsText.value.trim(),
    ttsVoice.value,
    ttsLang.value,
    ttsSpeed.value,
  )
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
})

onUnmounted(() => {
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
      <section v-if="!envStore.asrReady" class="banner banner-warn">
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

      <ErrorCard
        v-if="voiceStore.asrError"
        :error="voiceStore.asrError"
        @dismiss="voiceStore.asrError = null"
      />

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">导入本地音频文件</h3>
            <p class="section-sub">支持 wav / mp3 / m4a / flac / ogg / webm，单文件上限 500 MiB（纯本地推理）</p>
          </div>
          <span class="badge" :class="envStore.asrReady ? 'badge-ok' : 'badge-neutral'">
            {{ envStore.asrReady ? 'asr-venv 已就绪' : '待安装' }}
          </span>
        </div>
        <div class="panel-body form-stack">
          <div class="input-row">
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

          <div class="form-grid-3">
            <div class="form-field">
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
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">计算设备</label>
              <select v-model="asrDevice" class="select">
                <option value="cpu">CPU（int8 · 默认稳定）</option>
                <option value="auto">自动（CUDA 缺库平滑回退 CPU）</option>
                <option v-if="envStore.isTorch" value="cuda">CUDA（需 cudnn/cublas）</option>
              </select>
            </div>
          </div>

          <div class="action-row">
            <button
              v-if="!voiceStore.asrRunning"
              type="button"
              class="btn btn-primary"
              :disabled="!envStore.asrReady || !audioPath"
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
                  ? `语言：${voiceStore.asrResult.language || '未知'} · 设备：${voiceStore.asrResult.device_used} · 时长：${voiceStore.asrResult.duration_sec.toFixed(1)}s`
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
              :disabled="!voiceStore.asrResult?.srt"
              @click="exportTranscript(voiceStore.asrResult?.srt || '', 'srt')"
            >
              <Download :size="12" />
              <span>导出 SRT</span>
            </button>
          </div>
        </div>
        <div class="panel-body">
          <div v-if="voiceStore.asrSegments.length === 0" class="empty-hint">
            尚未产生转写结果，选择音频并点击「开始转写」后将实时展示分段字幕。
          </div>
          <div v-else class="segment-list">
            <div v-for="(seg, idx) in voiceStore.asrSegments" :key="idx" class="segment-row">
              <span class="seg-time font-mono tabular-nums">
                {{ formatTS(seg.start) }} - {{ formatTS(seg.end) }}
              </span>
              <span class="seg-text">{{ seg.text }}</span>
            </div>
          </div>
        </div>
      </section>
    </template>

    <!-- Tab 2: TTS 文字转语音 -->
    <template v-else>
      <section v-if="!envStore.ttsReady" class="banner banner-warn">
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>尚未安装语音合成环境（tts-venv）</strong>
          <span>将使用独立虚拟环境安装 <code>kokoro</code> 与 <code>misaki[zh]</code>（仅支持中/英，不含日语）。</span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingTTS"
          @click="handleInstallTTS"
        >
          <Loader2 v-if="envStore.installingTTS" :size="12" class="spin" />
          <Download v-else :size="12" />
          <span>{{ envStore.installingTTS ? '安装中…' : '一键安装 tts-venv' }}</span>
        </button>
      </section>

      <section v-if="!envStore.espeakFound" class="banner banner-warn">
        <AlertTriangle :size="15" class="banner-icon" />
        <div class="banner-content">
          <strong>未检测到系统依赖 espeak-ng</strong>
          <span>{{ espeakGuide }}</span>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-secondary"
          :disabled="envStore.detecting"
          @click="envStore.detect()"
        >
          <RefreshCw :size="12" :class="{ spin: envStore.detecting }" />
          <span>重新检测</span>
        </button>
      </section>

      <ErrorCard
        v-if="voiceStore.ttsError"
        :error="voiceStore.ttsError"
        @dismiss="voiceStore.ttsError = null"
      />

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">Kokoro 本地文字转语音</h3>
            <p class="section-sub">支持中文（z）、美式英语（a）、英式英语（b），单次最多 5000 字符</p>
          </div>
          <div class="btn-group">
            <span class="badge" :class="envStore.ttsReady ? 'badge-ok' : 'badge-neutral'">
              {{ envStore.ttsReady ? 'tts-venv 已就绪' : '待安装' }}
            </span>
            <span class="badge" :class="envStore.espeakFound ? 'badge-ok' : 'badge-warn'">
              <CheckCircle2 v-if="envStore.espeakFound" :size="11" />
              <span>{{ envStore.espeakFound ? 'espeak-ng 就绪' : '缺 espeak-ng' }}</span>
            </span>
          </div>
        </div>
        <div class="panel-body form-stack">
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

          <div class="form-grid-3">
            <div class="form-field">
              <label class="field-label">语言</label>
              <select v-model="ttsLang" class="select" @change="handleLangChange">
                <option value="z">中文（普通话 · z）</option>
                <option value="a">美式英语 (a)</option>
                <option value="b">英式英语 (b)</option>
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">音色</label>
              <select v-model="ttsVoice" class="select">
                <option v-for="v in filteredVoices" :key="v.id" :value="v.id">
                  {{ v.label }}
                </option>
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">
                <span>语速</span>
                <span class="field-hint tabular-nums">{{ ttsSpeed.toFixed(2) }}x</span>
              </label>
              <input
                v-model.number="ttsSpeed"
                type="range"
                min="0.7"
                max="1.5"
                step="0.05"
                class="range-input"
              />
            </div>
          </div>

          <div class="action-row">
            <button
              v-if="!voiceStore.ttsRunning"
              type="button"
              class="btn btn-primary"
              :disabled="!envStore.ttsReady || !envStore.espeakFound || !ttsText.trim()"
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
              <span>正在合成 24kHz WAV 音频（首次使用将下载 Kokoro 权重）…</span>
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
            </p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" @click="saveWAV">
            <Download :size="12" />
            <span>另存为 WAV</span>
          </button>
        </div>
        <div class="panel-body">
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

.form-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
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

.empty-hint {
  font-size: 12.5px;
  color: var(--text-secondary);
  padding: 16px 0;
  text-align: center;
}

.range-input {
  width: 100%;
  accent-color: var(--accent);
}

.audio-player {
  width: 100%;
}
</style>
