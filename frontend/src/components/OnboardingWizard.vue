<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  RefreshCw,
} from 'lucide-vue-next'
import ErrorCard from './ErrorCard.vue'
import LogPanel from './LogPanel.vue'
import { formatMemoryTier, formatUVSource } from '@/lib/format'
import { EVENTS, onEvent, type LogLine, type TaskLogEventPayload } from '@/lib/wails'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'

const props = defineProps<{
  open: boolean
}>()

const emit = defineEmits<{
  completed: []
  skip: []
}>()

const appStore = useAppStore()
const envStore = useEnvStore()

const step = ref<1 | 2 | 3>(1)
const hfMode = ref<'mirror' | 'official' | 'custom'>('mirror')
const customHfEndpoint = ref('')
const pypiMode = ref<'tsinghua' | 'official' | 'custom'>('tsinghua')
const customPypiMirror = ref('')
const installLogs = ref<LogLine[]>([])
const ackUnsupported = ref(false)
const saving = ref(false)

let unsubLog: (() => void) | null = null

const TSINGHUA_PYPI = 'https://pypi.tuna.tsinghua.edu.cn/simple'
const HF_MIRROR = 'https://hf-mirror.com'
const HF_OFFICIAL = 'https://huggingface.co'

const resolvedHfEndpoint = computed(() => {
  if (hfMode.value === 'mirror') return HF_MIRROR
  if (hfMode.value === 'official') return HF_OFFICIAL
  return customHfEndpoint.value.trim() || HF_MIRROR
})

const resolvedPypiMirror = computed(() => {
  if (pypiMode.value === 'tsinghua') return TSINGHUA_PYPI
  if (pypiMode.value === 'official') return ''
  return customPypiMirror.value.trim()
})

const canSkip = computed(() => envStore.archSupported || ackUnsupported.value)

function hydrateMirrors(): void {
  const cfg = appStore.settings
  if (!cfg) return
  const hf = (cfg.hf_endpoint || '').trim()
  if (!hf || hf === HF_MIRROR) {
    hfMode.value = 'mirror'
  } else if (hf === HF_OFFICIAL) {
    hfMode.value = 'official'
  } else {
    hfMode.value = 'custom'
    customHfEndpoint.value = hf
  }

  const py = (cfg.pypi_mirror || '').trim()
  if (!py) {
    pypiMode.value = 'official'
  } else if (py === TSINGHUA_PYPI) {
    pypiMode.value = 'tsinghua'
  } else {
    pypiMode.value = 'custom'
    customPypiMirror.value = py
  }
}

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      hydrateMirrors()
      step.value = 1
      ackUnsupported.value = false
    }
  },
  { immediate: true },
)

onMounted(() => {
  unsubLog = onEvent<TaskLogEventPayload>(EVENTS.TASK_LOG, (ev) => {
    if (ev.kind === 'env_install' && ev.payload) {
      installLogs.value = [...installLogs.value.slice(-1999), ev.payload]
    }
  })
})

onUnmounted(() => {
  if (unsubLog) {
    unsubLog()
    unsubLog = null
  }
})

async function handleRedetect(): Promise<void> {
  await envStore.detect()
}

async function saveMirrorAndNext(): Promise<void> {
  if (!appStore.settings) {
    step.value = 3
    return
  }
  saving.value = true
  try {
    await appStore.saveSettings({
      ...appStore.settings,
      hf_endpoint: resolvedHfEndpoint.value,
      pypi_mirror: resolvedPypiMirror.value,
    })
    step.value = 3
  } finally {
    saving.value = false
  }
}

async function handleInstallMLX(): Promise<void> {
  installLogs.value = []
  await envStore.installMLX(resolvedPypiMirror.value, false)
}

async function handleFinish(): Promise<void> {
  if (!appStore.settings) {
    emit('completed')
    return
  }
  saving.value = true
  try {
    const ok = await appStore.saveSettings({
      ...appStore.settings,
      hf_endpoint: resolvedHfEndpoint.value,
      pypi_mirror: resolvedPypiMirror.value,
      onboarding_done: true,
    })
    if (ok) {
      emit('completed')
    }
  } finally {
    saving.value = false
  }
}

async function handleSkipLater(): Promise<void> {
  if (!canSkip.value) return
  if (appStore.settings && !appStore.settings.onboarding_done) {
    await appStore.saveSettings({
      ...appStore.settings,
      onboarding_done: true,
    })
  }
  emit('skip')
}
</script>

<template>
  <div v-if="open" class="modal-backdrop">
    <div class="modal-dialog wide" role="dialog" aria-modal="true">
      <div class="modal-header">
        <div class="wizard-brand">
          <div class="wizard-logo">
            <Cpu :size="15" />
          </div>
          <div>
            <h3 class="modal-title">欢迎使用 MLX 工作台</h3>
            <p class="section-sub">完成 3 步环境准备，即可开始本地微调与导出</p>
          </div>
        </div>
        <div class="wizard-steps">
          <span class="step-pill" :class="{ active: step === 1, done: step > 1 }">1 硬件检测</span>
          <span class="step-pill" :class="{ active: step === 2, done: step > 2 }">2 镜像源</span>
          <span class="step-pill" :class="{ active: step === 3 }">3 安装环境</span>
        </div>
      </div>

      <div class="modal-body">
        <ErrorCard :error="envStore.error" @dismiss="envStore.clearError()" />
        <ErrorCard :error="appStore.error" @dismiss="appStore.clearError()" />

        <!-- 步骤 1：硬件检测 -->
        <template v-if="step === 1">
          <div v-if="envStore.status && !envStore.archSupported" class="banner banner-err">
            <AlertTriangle :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>当前设备架构不受支持（{{ envStore.status.arch }}）</strong>
              <div>
                MLX 训练与推理依赖 Apple Silicon（M1 / M2 / M3 / M4，arm64 架构）。你可以仅以只读方式浏览界面或历史记录。
              </div>
              <label class="checkbox-label ack-check">
                <input v-model="ackUnsupported" type="checkbox" />
                <span>我已了解当前设备不支持 MLX 训练，仅查看环境与历史数据</span>
              </label>
            </div>
          </div>

          <div class="kpi-strip">
            <div class="kpi-card">
              <div class="kpi-label">芯片型号</div>
              <div class="kpi-value kpi-sm">{{ envStore.status?.chip_name || '检测中…' }}</div>
              <div class="kpi-sub">架构：{{ envStore.status?.arch || '—' }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">统一内存</div>
              <div class="kpi-value">
                {{ envStore.status ? `${envStore.status.total_mem_gb.toFixed(0)} GB` : '—' }}
              </div>
              <div class="kpi-sub">
                {{ envStore.status ? formatMemoryTier(envStore.status.memory_tier) : '—' }}
              </div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">可用磁盘空间</div>
              <div class="kpi-value">
                {{ envStore.status ? `${envStore.status.free_disk_gb.toFixed(0)} GB` : '—' }}
              </div>
              <div class="kpi-sub">建议保留 30 GB 以上</div>
            </div>
          </div>

          <div class="status-list">
            <div class="status-row">
              <span class="status-label">Python 环境管理器（uv）</span>
              <div class="status-right">
                <span
                  class="badge"
                  :class="envStore.uvReady ? 'badge-ok' : 'badge-warn'"
                >
                  {{ envStore.status ? formatUVSource(envStore.status.uv_source) : '检测中' }}
                </span>
              </div>
            </div>
            <div class="status-row">
              <span class="status-label">独立 MLX 虚拟环境（mlx-venv）</span>
              <span class="badge" :class="envStore.mlxReady ? 'badge-ok' : 'badge-warn'">
                {{ envStore.mlxReady ? '已就绪' : '待安装' }}
              </span>
            </div>
            <div v-if="envStore.status?.mlx_lm_version" class="status-row">
              <span class="status-label">已安装组件版本</span>
              <span class="path-text tabular-nums">
                mlx-lm {{ envStore.status.mlx_lm_version }} · mlx {{ envStore.status.mlx_version }}
              </span>
            </div>
          </div>

          <div>
            <button
              type="button"
              class="btn btn-secondary btn-sm"
              :disabled="envStore.detecting"
              @click="handleRedetect"
            >
              <RefreshCw :size="13" :class="{ spin: envStore.detecting }" />
              <span>{{ envStore.detecting ? '正在重新检测…' : '重新检测硬件与环境' }}</span>
            </button>
          </div>
        </template>

        <!-- 步骤 2：镜像源选择 -->
        <template v-else-if="step === 2">
          <div class="form-field">
            <span class="field-label">Hugging Face 下载源</span>
            <div class="radio-cards">
              <label class="radio-card" :class="{ selected: hfMode === 'mirror' }">
                <input v-model="hfMode" type="radio" value="mirror" />
                <div>
                  <div class="radio-title">国内镜像（hf-mirror.com）</div>
                  <div class="radio-desc">国内网络推荐，下载模型权重更快更稳定</div>
                </div>
              </label>
              <label class="radio-card" :class="{ selected: hfMode === 'official' }">
                <input v-model="hfMode" type="radio" value="official" />
                <div>
                  <div class="radio-title">官方直连（huggingface.co）</div>
                  <div class="radio-desc">海外网络或已配置代理时使用</div>
                </div>
              </label>
              <label class="radio-card" :class="{ selected: hfMode === 'custom' }">
                <input v-model="hfMode" type="radio" value="custom" />
                <div>
                  <div class="radio-title">自定义地址</div>
                  <div class="radio-desc">填写自建或企业镜像端点</div>
                </div>
              </label>
            </div>
            <input
              v-if="hfMode === 'custom'"
              v-model="customHfEndpoint"
              type="text"
              class="input"
              placeholder="例如 https://hf-mirror.com"
            />
          </div>

          <div class="form-field">
            <span class="field-label">PyPI 依赖安装镜像</span>
            <div class="radio-cards">
              <label class="radio-card" :class="{ selected: pypiMode === 'tsinghua' }">
                <input v-model="pypiMode" type="radio" value="tsinghua" />
                <div>
                  <div class="radio-title">清华镜像源（推荐）</div>
                  <div class="radio-desc font-mono">pypi.tuna.tsinghua.edu.cn</div>
                </div>
              </label>
              <label class="radio-card" :class="{ selected: pypiMode === 'official' }">
                <input v-model="pypiMode" type="radio" value="official" />
                <div>
                  <div class="radio-title">PyPI 官方源</div>
                  <div class="radio-desc">使用默认官方索引地址</div>
                </div>
              </label>
              <label class="radio-card" :class="{ selected: pypiMode === 'custom' }">
                <input v-model="pypiMode" type="radio" value="custom" />
                <div>
                  <div class="radio-title">自定义镜像源</div>
                  <div class="radio-desc">填写其他 simple 索引地址</div>
                </div>
              </label>
            </div>
            <input
              v-if="pypiMode === 'custom'"
              v-model="customPypiMirror"
              type="text"
              class="input"
              placeholder="例如 https://mirrors.aliyun.com/pypi/simple/"
            />
          </div>
        </template>

        <!-- 步骤 3：一键安装 mlx-venv -->
        <template v-else>
          <div v-if="envStore.mlxReady" class="banner banner-ok">
            <CheckCircle2 :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>MLX 独立运行环境已就绪</strong>
              <div>
                Python {{ envStore.status?.python_version }} · mlx {{ envStore.status?.mlx_version }} · mlx-lm
                {{ envStore.status?.mlx_lm_version }}
              </div>
            </div>
          </div>
          <div v-else class="banner banner-info">
            <Download :size="16" class="banner-icon" />
            <div class="banner-content">
              将使用 <strong>uv</strong> 创建独立隔离环境 <code>mlx-venv</code>，不会改动系统 Python。首次安装通常需要 1～3 分钟。
            </div>
          </div>

          <div class="install-actions">
            <button
              type="button"
              class="btn btn-primary"
              :disabled="envStore.installingMLX || !envStore.archSupported"
              @click="handleInstallMLX"
            >
              <Loader2 v-if="envStore.installingMLX" :size="14" class="spin" />
              <Download v-else :size="14" />
              <span>
                {{
                  envStore.installingMLX
                    ? '正在安装 mlx-venv…'
                    : envStore.mlxReady
                      ? '重新验证安装'
                      : '一键安装 mlx-venv'
                }}
              </span>
            </button>
            <button
              type="button"
              class="btn btn-secondary"
              :disabled="envStore.detecting"
              @click="handleRedetect"
            >
              <RefreshCw :size="13" :class="{ spin: envStore.detecting }" />
              <span>刷新状态</span>
            </button>
          </div>

          <LogPanel
            :logs="installLogs"
            title="环境安装实时日志"
            empty-text="点击「一键安装 mlx-venv」后将在此实时显示下载与安装进度。"
            max-height="230px"
            show-clear
            @clear="installLogs = []"
          />
        </template>
      </div>

      <div class="modal-footer wizard-footer">
        <button
          type="button"
          class="btn btn-ghost"
          :disabled="!canSkip || envStore.installingMLX || saving"
          @click="handleSkipLater"
        >
          稍后在环境设置配置
        </button>

        <div class="footer-right">
          <button
            v-if="step > 1"
            type="button"
            class="btn btn-secondary"
            :disabled="envStore.installingMLX || saving"
            @click="step = step === 3 ? 2 : 1"
          >
            <ArrowLeft :size="13" />
            <span>上一步</span>
          </button>

          <button
            v-if="step === 1"
            type="button"
            class="btn btn-primary"
            :disabled="!envStore.archSupported"
            @click="step = 2"
          >
            <span>下一步：选择镜像源</span>
            <ArrowRight :size="13" />
          </button>

          <button
            v-else-if="step === 2"
            type="button"
            class="btn btn-primary"
            :disabled="saving"
            @click="saveMirrorAndNext"
          >
            <span>保存并继续</span>
            <ArrowRight :size="13" />
          </button>

          <button
            v-else
            type="button"
            class="btn btn-primary"
            :disabled="!envStore.mlxReady || envStore.installingMLX || saving"
            @click="handleFinish"
          >
            <CheckCircle2 :size="14" />
            <span>完成并进入工作台</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.wizard-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.wizard-logo {
  width: 30px;
  height: 30px;
  border-radius: 7px;
  background: var(--accent);
  color: #ffffff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.wizard-steps {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.step-pill {
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 500;
  color: var(--text-secondary);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.step-pill.active {
  background: var(--accent-soft);
  border-color: #c5dbf8;
  color: var(--accent-text);
}

.step-pill.done {
  background: var(--status-ok-bg);
  border-color: #bce5cf;
  color: var(--status-ok);
}

.kpi-sm {
  font-size: 14px;
}

.ack-check {
  margin-top: 8px;
  font-size: 12px;
  color: #8f1d22;
}

.status-list {
  border: 1px solid var(--border-default);
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  overflow: hidden;
}

.status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 13px;
  border-bottom: 1px solid #e7ebf2;
  font-size: 12.5px;
}

.status-row:last-child {
  border-bottom: 0;
}

.status-label {
  color: var(--text-primary);
}

.status-right {
  display: flex;
  align-items: center;
  gap: 6px;
}

.radio-cards {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.radio-card {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 10px 11px;
  border: 1px solid var(--border-default);
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  cursor: pointer;
}

.radio-card.selected {
  background: var(--accent-soft);
  border-color: var(--accent);
}

.radio-card input {
  margin-top: 2px;
  accent-color: var(--accent);
}

.radio-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.radio-desc {
  margin-top: 2px;
  font-size: 11px;
  color: var(--text-secondary);
}

.install-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.wizard-footer {
  justify-content: space-between;
}

.footer-right {
  display: flex;
  align-items: center;
  gap: 8px;
}
</style>
