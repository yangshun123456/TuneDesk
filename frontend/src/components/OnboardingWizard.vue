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
import { formatMemoryTier, formatProviderLabel, formatUVSource } from '@/lib/format'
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
const pypiMode = ref<'tsinghua' | 'default'>('tsinghua')
const pythonInstallMirror = ref('')
const preferredProvider = ref('')
const preferredGpuIndex = ref(-1)
const experimentalQlora = ref(false)
const pytorchIndexUrl = ref('')
const installLogs = ref<LogLine[]>([])
const ackUnsupported = ref(false)
const saving = ref(false)

let unsubLog: (() => void) | null = null

const TSINGHUA_PYPI_URL = 'https://pypi.tuna.tsinghua.edu.cn/simple'
const HF_MIRROR = 'https://hf-mirror.com'
const HF_OFFICIAL = 'https://huggingface.co'
const NPM_PYTHON_MIRROR = 'https://registry.npmmirror.com/-/binary/python-build-standalone/'
const NJU_PYTHON_MIRROR = 'https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone/'

const venvName = computed(() => (envStore.isTorch ? 'torch-venv' : 'mlx-venv'))
const isDirectML = computed(() => envStore.isTorch && envStore.provider === 'directml')
const showExperimentalQLoRA = computed(() => {
  if (!envStore.isTorch) return false
  const eff = (preferredProvider.value || envStore.provider || '').toLowerCase()
  return eff === 'xpu' || eff === 'rocm'
})
const hasDirectMLWarningInCaps = computed(() =>
  Boolean(envStore.capabilities?.warnings?.some((w) => w.includes('DirectML'))),
)

const resolvedHfEndpoint = computed(() => {
  if (hfMode.value === 'mirror') return HF_MIRROR
  if (hfMode.value === 'official') return HF_OFFICIAL
  return customHfEndpoint.value.trim() || HF_MIRROR
})

const resolvedPypiMirror = computed<'tsinghua' | 'default'>(() =>
  pypiMode.value === 'default' ? 'default' : 'tsinghua',
)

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
  pypiMode.value = py === 'default' ? 'default' : 'tsinghua'
  pythonInstallMirror.value = cfg.python_install_mirror || ''
  preferredProvider.value = cfg.preferred_provider || ''
  preferredGpuIndex.value =
    typeof cfg.preferred_gpu_index === 'number' ? cfg.preferred_gpu_index : -1
  experimentalQlora.value = Boolean(cfg.experimental_qlora)
  pytorchIndexUrl.value = cfg.pytorch_index_url || ''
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

function goToStep(target: 1 | 2 | 3): void {
  envStore.clearError()
  appStore.clearError()
  step.value = target
}

async function handleRedetect(): Promise<void> {
  await envStore.detect()
}

async function saveMirrorAndNext(): Promise<void> {
  if (!appStore.settings) {
    goToStep(3)
    return
  }
  saving.value = true
  try {
    const ok = await appStore.saveSettings({
      ...appStore.settings,
      hf_endpoint: resolvedHfEndpoint.value,
      pypi_mirror: resolvedPypiMirror.value,
      python_install_mirror: pythonInstallMirror.value.trim(),
      preferred_provider: envStore.isTorch ? preferredProvider.value : appStore.settings.preferred_provider,
      preferred_gpu_index: envStore.isTorch ? Number(preferredGpuIndex.value) : appStore.settings.preferred_gpu_index,
      experimental_qlora: envStore.isTorch ? experimentalQlora.value : appStore.settings.experimental_qlora,
      pytorch_index_url: envStore.isTorch ? pytorchIndexUrl.value.trim() : appStore.settings.pytorch_index_url,
    })
    if (ok) {
      if (envStore.isTorch) {
        await envStore.detect()
      }
      step.value = 3
    }
  } finally {
    saving.value = false
  }
}

async function handleInstallRuntime(): Promise<void> {
  installLogs.value = []
  await envStore.installRuntime(resolvedPypiMirror.value, false)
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
      python_install_mirror: pythonInstallMirror.value.trim(),
      preferred_provider: envStore.isTorch ? preferredProvider.value : appStore.settings.preferred_provider,
      preferred_gpu_index: envStore.isTorch ? Number(preferredGpuIndex.value) : appStore.settings.preferred_gpu_index,
      experimental_qlora: envStore.isTorch ? experimentalQlora.value : appStore.settings.experimental_qlora,
      pytorch_index_url: envStore.isTorch ? pytorchIndexUrl.value.trim() : appStore.settings.pytorch_index_url,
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
            <h3 class="modal-title">欢迎使用 TuneDesk</h3>
            <p class="section-sub">完成 3 步环境准备，即可开始本地微调与导出</p>
          </div>
        </div>
        <div class="wizard-steps">
          <span class="step-pill" :class="{ active: step === 1, done: step > 1 }">1 硬件检测</span>
          <span class="step-pill" :class="{ active: step === 2, done: step > 2 }">
            {{ envStore.isTorch ? '2 后端与镜像源' : '2 镜像源' }}
          </span>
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
              <div v-if="envStore.isTorch">
                Windows PyTorch 运行环境仅支持 64 位 x86_64（amd64）系统。你可以仅以只读方式浏览界面或历史记录。
              </div>
              <div v-else>
                MLX 训练与推理依赖 Apple Silicon（M1 / M2 / M3 / M4，arm64 架构）。你可以仅以只读方式浏览界面或历史记录。
              </div>
              <label class="checkbox-label ack-check">
                <input v-model="ackUnsupported" type="checkbox" />
                <span>我已了解当前设备不支持本地训练，仅查看环境与历史数据</span>
              </label>
            </div>
          </div>

          <div v-if="envStore.providerMismatch" class="banner banner-warn">
            <AlertTriangle :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>已安装的计算后端与当前选择不一致</strong>
              <div>
                当前选择：{{ formatProviderLabel(envStore.provider) }}，已安装
                <code>{{ venvName }}</code>：{{ formatProviderLabel(envStore.status?.installed_provider || '') }}。
                请在后续步骤重新安装/重建 <code>{{ venvName }}</code>。
              </div>
            </div>
          </div>

          <div v-if="isDirectML && !hasDirectMLWarningInCaps" class="banner banner-warn">
            <AlertTriangle :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>DirectML 轻量兜底风险提示</strong>
              <div>
                建议 0.5B–3B 小模型 LoRA，速度较慢；不支持 bitsandbytes QLoRA，且不代表官方 Windows ROCm 支持。
              </div>
            </div>
          </div>

          <div
            v-for="w in envStore.isTorch ? envStore.capabilities?.warnings || [] : []"
            :key="w"
            class="banner banner-warn"
          >
            <AlertTriangle :size="16" class="banner-icon" />
            <div class="banner-content">{{ w }}</div>
          </div>

          <div class="kpi-strip">
            <div class="kpi-card">
              <div class="kpi-label">{{ envStore.isTorch ? 'GPU / 设备' : '芯片型号' }}</div>
              <div class="kpi-value kpi-sm">
                {{
                  envStore.isTorch
                    ? envStore.status?.selected_gpu?.name || envStore.status?.chip_name || '检测中…'
                    : envStore.status?.chip_name || '检测中…'
                }}
              </div>
              <div class="kpi-sub">
                <template v-if="envStore.isTorch">
                  后端：{{ formatProviderLabel(envStore.provider) }} · {{ envStore.status?.arch || '—' }}
                </template>
                <template v-else>架构：{{ envStore.status?.arch || '—' }}</template>
              </div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">
                {{ envStore.isTorch ? (envStore.vramGB > 0 ? '显存（VRAM）' : '系统内存') : '统一内存' }}
              </div>
              <div class="kpi-value">
                <template v-if="envStore.isTorch && envStore.vramGB > 0">
                  {{ envStore.vramGB.toFixed(1) }} GB
                </template>
                <template v-else>
                  {{ envStore.status ? `${envStore.status.total_mem_gb.toFixed(0)} GB` : '—' }}
                </template>
              </div>
              <div class="kpi-sub">
                <template v-if="envStore.isTorch && envStore.vramGB > 0">
                  {{
                    envStore.status?.selected_gpu?.vram_uncertain
                      ? '显存为系统估算值'
                      : `系统内存 ${envStore.status?.total_mem_gb.toFixed(0) || '—'} GB`
                  }}
                </template>
                <template v-else>
                  {{ envStore.status ? formatMemoryTier(envStore.status.memory_tier) : '—' }}
                </template>
              </div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">可用磁盘空间</div>
              <div class="kpi-value">
                {{ envStore.status ? `${envStore.status.free_disk_gb.toFixed(0)} GB` : '—' }}
              </div>
              <div class="kpi-sub">
                <template v-if="envStore.isTorch && envStore.capabilities?.required_free_disk_gb">
                  建议保留 ≥ {{ envStore.capabilities.required_free_disk_gb }} GB
                </template>
                <template v-else>建议保留 30 GB 以上</template>
              </div>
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
              <span class="status-label">
                {{ envStore.isTorch ? '独立 PyTorch 虚拟环境（torch-venv）' : '独立 MLX 虚拟环境（mlx-venv）' }}
              </span>
              <span class="badge" :class="envStore.runtimeReady ? 'badge-ok' : 'badge-warn'">
                {{ envStore.runtimeReady ? '已就绪' : '待安装' }}
              </span>
            </div>
            <div v-if="envStore.isTorch" class="status-row">
              <span class="status-label">llama-server（GGUF 对话推理）</span>
              <span class="badge" :class="envStore.llamaServerPath ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.llamaServerPath ? '已检测到' : '未检测到（可选）' }}
              </span>
            </div>
            <div v-if="envStore.isTorch && envStore.status?.torch_version" class="status-row">
              <span class="status-label">已安装组件版本</span>
              <span class="path-text tabular-nums">
                torch {{ envStore.status.torch_version }} · {{ formatProviderLabel(envStore.status.installed_provider || envStore.provider) }}
              </span>
            </div>
            <div v-else-if="!envStore.isTorch && envStore.status?.mlx_lm_version" class="status-row">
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

        <!-- 步骤 2：后端与镜像源选择 -->
        <template v-else-if="step === 2">
          <div v-if="envStore.isTorch" class="form-grid-2">
            <div class="form-field">
              <label class="field-label">计算后端（Provider）</label>
              <select v-model="preferredProvider" class="select">
                <option value="">自动推荐（当前：{{ formatProviderLabel(envStore.status?.selected_gpu?.recommended_provider || envStore.provider) }}）</option>
                <option value="cuda">CUDA（NVIDIA 显卡）</option>
                <option value="xpu">Intel XPU（Arc / Core Ultra）</option>
                <option value="rocm">AMD ROCm（仅官方 Win11 支持型号）</option>
                <option value="directml">DirectML（通用兜底，建议 0.5B–3B）</option>
                <option value="cpu">CPU 模式（仅流程验证）</option>
              </select>
            </div>
            <div class="form-field">
              <label class="field-label">目标 GPU 设备</label>
              <select v-model.number="preferredGpuIndex" class="select">
                <option :value="-1">自动选择首选 GPU</option>
                <option v-for="gpu in envStore.gpuCandidates" :key="gpu.index" :value="gpu.index">
                  #{{ gpu.index }} {{ gpu.name }}（{{ gpu.vram_gb > 0 ? `${gpu.vram_gb.toFixed(1)} GB` : '显存未知' }}）
                </option>
              </select>
            </div>
          </div>

          <div v-if="envStore.isTorch" class="form-field">
            <label class="field-label">PyTorch Wheel 索引源（可选覆盖）</label>
            <input
              v-model="pytorchIndexUrl"
              type="text"
              class="input font-mono"
              placeholder="留空自动匹配当前后端默认源（DirectML 跟随下方 PyPI 镜像）"
            />
          </div>

          <label v-if="showExperimentalQLoRA" class="checkbox-label">
            <input v-model="experimentalQlora" type="checkbox" />
            <span>启用实验性 QLoRA（仅 XPU / ROCm 可选，可能存在驱动兼容性风险）</span>
          </label>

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
            <div class="radio-cards radio-cards-2">
              <label class="radio-card" :class="{ selected: pypiMode === 'tsinghua' }">
                <input v-model="pypiMode" type="radio" value="tsinghua" />
                <div>
                  <div class="radio-title">清华镜像源（推荐）</div>
                  <div class="radio-desc font-mono">{{ TSINGHUA_PYPI_URL }}</div>
                </div>
              </label>
              <label class="radio-card" :class="{ selected: pypiMode === 'default' }">
                <input v-model="pypiMode" type="radio" value="default" />
                <div>
                  <div class="radio-title">PyPI 官方源</div>
                  <div class="radio-desc">使用默认官方索引地址</div>
                </div>
              </label>
            </div>
          </div>

          <div class="form-field">
            <label class="field-label">Python 下载镜像（可选，用于 uv 拉取 Python 3.12）</label>
            <input
              v-model="pythonInstallMirror"
              type="text"
              class="input font-mono"
              placeholder="留空使用 uv 默认源（GitHub）；若下载 Python 超时可点下方快捷镜像"
            />
            <div class="quick-links">
              <button type="button" class="link-btn" @click="pythonInstallMirror = NPM_PYTHON_MIRROR">设为淘宝镜像</button>
              <button type="button" class="link-btn" @click="pythonInstallMirror = NJU_PYTHON_MIRROR">设为南大镜像</button>
              <button type="button" class="link-btn" @click="pythonInstallMirror = ''">留空（官方源）</button>
            </div>
          </div>
        </template>

        <!-- 步骤 3：一键安装运行时环境 -->
        <template v-else>
          <div v-if="envStore.providerMismatch" class="banner banner-warn">
            <AlertTriangle :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>检测到计算后端变更，建议重建 {{ venvName }}</strong>
              <div>
                目标后端为 {{ formatProviderLabel(envStore.provider) }}，当前已安装为
                {{ formatProviderLabel(envStore.status?.installed_provider || '') }}。
              </div>
            </div>
          </div>
          <div v-else-if="envStore.runtimeReady" class="banner banner-ok">
            <CheckCircle2 :size="16" class="banner-icon" />
            <div class="banner-content">
              <strong>{{ envStore.isTorch ? 'PyTorch 独立运行环境已就绪' : 'MLX 独立运行环境已就绪' }}</strong>
              <div v-if="envStore.isTorch">
                Python {{ envStore.status?.python_version }} · PyTorch {{ envStore.status?.torch_version }} ·
                {{ formatProviderLabel(envStore.status?.installed_provider || envStore.provider) }}
              </div>
              <div v-else>
                Python {{ envStore.status?.python_version }} · mlx {{ envStore.status?.mlx_version }} · mlx-lm
                {{ envStore.status?.mlx_lm_version }}
              </div>
            </div>
          </div>
          <div v-else class="banner banner-info">
            <Download :size="16" class="banner-icon" />
            <div class="banner-content">
              将使用 <strong>uv</strong> 创建独立隔离环境 <code>{{ venvName }}</code>，不会改动系统 Python。
              <template v-if="envStore.isTorch && envStore.capabilities?.install_size_hint_gb">
                预计下载安装体积 {{ envStore.capabilities.install_size_hint_gb }}。
              </template>
              <template v-else>首次安装通常需要 1～3 分钟。</template>
            </div>
          </div>

          <div class="install-actions">
            <button
              type="button"
              class="btn btn-primary"
              :disabled="envStore.installingRuntime || !envStore.archSupported"
              @click="handleInstallRuntime"
            >
              <Loader2 v-if="envStore.installingRuntime" :size="14" class="spin" />
              <Download v-else :size="14" />
              <span>
                {{
                  envStore.installingRuntime
                    ? `正在安装 ${venvName}…`
                    : envStore.providerMismatch
                      ? `重建 ${venvName}`
                      : envStore.runtimeReady
                        ? '重新验证安装'
                        : `一键安装 ${venvName}`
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
            :empty-text="`点击「一键安装 ${venvName}」后将在此实时显示下载与安装进度。`"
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
          :disabled="!canSkip || envStore.installingRuntime || saving"
          @click="handleSkipLater"
        >
          稍后在环境设置配置
        </button>

        <div class="footer-right">
          <button
            v-if="step > 1"
            type="button"
            class="btn btn-secondary"
            :disabled="envStore.installingRuntime || saving"
            @click="goToStep(step === 3 ? 2 : 1)"
          >
            <ArrowLeft :size="13" />
            <span>上一步</span>
          </button>

          <button
            v-if="step === 1"
            type="button"
            class="btn btn-primary"
            :disabled="!envStore.archSupported"
            @click="goToStep(2)"
          >
            <span>{{ envStore.isTorch ? '下一步：后端与镜像源' : '下一步：选择镜像源' }}</span>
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
            :disabled="!envStore.runtimeReady || envStore.providerMismatch || envStore.installingRuntime || saving"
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

.radio-cards-2 {
  grid-template-columns: repeat(2, minmax(0, 1fr));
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

.quick-links {
  display: flex;
  align-items: center;
  gap: 10px;
}

.link-btn {
  padding: 0;
  border: 0;
  background: transparent;
  color: var(--accent-text);
  font-size: 11.5px;
  cursor: pointer;
}

.link-btn:hover {
  text-decoration: underline;
}
</style>
