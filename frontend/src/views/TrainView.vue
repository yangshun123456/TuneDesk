<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  CheckCircle2,
  Flame,
  GitFork,
  History,
  LineChart,
  Loader2,
  Play,
  Square,
  Trash2,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import LossChart from '@/components/LossChart.vue'
import {
  formatClockETA,
  formatDuration,
  formatLR,
  formatRunStatus,
  formatTime,
  formatTrainMode,
  runStatusTone,
} from '@/lib/format'
import { parseTaskConflict, type RunConfig, type TrainingRunRecord } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useDatasetsStore } from '@/stores/datasets'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useTasksStore } from '@/stores/tasks'
import { useTrainStore } from '@/stores/train'

const envStore = useEnvStore()
const modelsStore = useModelsStore()
const datasetsStore = useDatasetsStore()
const trainStore = useTrainStore()
const tasksStore = useTasksStore()
const workbench = useWorkbench()

const activePreset = ref<'conservative' | 'balanced' | 'quality'>('balanced')
const form = ref<RunConfig>({
  name: '',
  base_model_id: '',
  dataset_id: '',
  mode: 'qlora',
  iters: 200,
  batch_size: 2,
  learning_rate: 0.0001,
  max_seq_length: 2048,
  num_layers: 16,
  lora_rank: 16,
  lora_scale: 20,
  lora_dropout: 0.05,
  grad_checkpoint: true,
  mask_prompt: true,
  steps_per_report: 10,
  steps_per_eval: 50,
  save_every: 100,
  val_batches: 10,
  seed: 42,
  parent_run_id: '',
  parent_checkpoint: '',
  provider: '',
  dtype: '',
})

const selectedRunId = ref('')
const deleteTarget = ref<TrainingRunRecord | null>(null)
const deleteFiles = ref(true)
const deleting = ref(false)
const resumeModalRun = ref<TrainingRunRecord | null>(null)
const resumeCheckpoint = ref('')

let estTimer: number | null = null
let clockTimer: number | null = null
let suppressEstimateWatch = false
const nowSec = ref(Math.floor(Date.now() / 1000))

const caps = computed(() => envStore.capabilities)
const isDirectML = computed(() => envStore.isTorch && envStore.provider === 'directml')
const canQLoRA = computed(() => (caps.value ? caps.value.supports_qlora : true))
const canDoRA = computed(() => (caps.value ? caps.value.supports_dora : true))
const canBF16 = computed(() => (caps.value ? caps.value.supports_bf16 : true))
const canFP16 = computed(() => (caps.value ? caps.value.supports_fp16 : true))

const qloraDisabledReason = computed(() => {
  if (canQLoRA.value) return ''
  const prov = (envStore.provider || '').toLowerCase()
  if (prov === 'directml') return 'DirectML 不支持 bitsandbytes 4-bit QLoRA'
  if (prov === 'xpu' || prov === 'rocm') {
    return '需在「环境设置」中开启实验性 QLoRA（不保证驱动兼容）'
  }
  return '当前计算后端不支持 QLoRA'
})

const doraDisabledReason = computed(() => {
  if (canDoRA.value) return ''
  return '当前计算后端不支持 DoRA'
})

const bf16DisabledReason = computed(() => {
  if (canBF16.value) return ''
  return '当前计算后端或显卡不支持 BF16 精度'
})

const fp16DisabledReason = computed(() => {
  if (canFP16.value) return ''
  return '当前计算后端不支持 FP16 精度'
})

const selectedBaseModel = computed(
  () => modelsStore.localModels.find((m) => m.id === form.value.base_model_id) ?? null,
)
const isMLXModelOnTorch = computed(
  () => envStore.isTorch && selectedBaseModel.value?.format === 'mlx',
)
const isCurrentModeDisabled = computed(
  () =>
    (form.value.mode === 'qlora' && !canQLoRA.value) ||
    (form.value.mode === 'dora' && !canDoRA.value),
)
const memTermLabel = computed(() =>
  envStore.isTorch && envStore.provider !== 'cpu' ? '显存' : envStore.isTorch ? '系统内存' : '内存',
)

watch(
  () => [canQLoRA.value, canDoRA.value, canBF16.value, canFP16.value],
  () => {
    if (form.value.mode === 'qlora' && !canQLoRA.value) {
      form.value.mode = 'lora'
    } else if (form.value.mode === 'dora' && !canDoRA.value) {
      form.value.mode = 'lora'
    }
    if (form.value.dtype === 'bf16' && !canBF16.value) {
      form.value.dtype = ''
    } else if (form.value.dtype === 'fp16' && !canFP16.value) {
      form.value.dtype = ''
    }
  },
  { immediate: true },
)

const isTraining = computed(() => tasksStore.activeTask?.kind === 'train')

const displayMetrics = computed(() => {
  const id = selectedRunId.value || trainStore.activeRunId
  if (!id) return []
  return trainStore.metricsByRun[id] ?? []
})

const latestTrainPoint = computed(() => {
  for (let i = displayMetrics.value.length - 1; i >= 0; i--) {
    if (displayMetrics.value[i].split !== 'val') return displayMetrics.value[i]
  }
  return null
})

function formatPPLSub(loss: number | undefined): string {
  if (loss === undefined || !Number.isFinite(loss) || loss < 0) return ''
  if (loss > 9.2) return '困惑度 >10000'
  const ppl = Math.exp(loss)
  return `约犹豫 ${ppl >= 100 ? Math.round(ppl) : ppl.toFixed(1)} 个词`
}

const latestValPoint = computed(() => {
  for (let i = displayMetrics.value.length - 1; i >= 0; i--) {
    if (displayMetrics.value[i].split === 'val') return displayMetrics.value[i]
  }
  return null
})

const displayedRun = computed<TrainingRunRecord | null>(() => {
  const id = selectedRunId.value || trainStore.activeRunId
  if (!id) return null
  return trainStore.runs.find((r) => r.id === id) ?? null
})

function parseTotalIters(configRaw: string | undefined): number {
  if (!configRaw) return 0
  const trimmed = configRaw.trim()
  if (trimmed.startsWith('{')) {
    try {
      const parsed = JSON.parse(trimmed) as { iters?: unknown }
      const n = Number(parsed.iters)
      return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0
    } catch {
      return 0
    }
  }
  const m = trimmed.match(/^\s*iters\s*:\s*(\d+)/m)
  if (!m) return 0
  const n = Number(m[1])
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0
}

const trainProgress = computed(() => {
  const run = displayedRun.value
  if (!run) return null
  const totalIters = parseTotalIters(run.config_yaml)
  const trainPts = displayMetrics.value.filter((p) => p.split !== 'val')
  const latestPt = trainPts.length > 0 ? trainPts[trainPts.length - 1] : null
  const currentStep = latestPt?.step ?? 0
  const pct =
    totalIters > 0 ? Math.min(100, Math.round((currentStep / totalIters) * 1000) / 10) : 0

  const isRunActive = run.status === 'running'
  const endSec = isRunActive ? nowSec.value : (run.finished_at ?? nowSec.value)
  const elapsedSec = run.started_at > 0 ? Math.max(0, endSec - run.started_at) : 0

  let secPerStep = 0
  // 优先用最近 6 个 train 指标点的实际时间戳差值计算步速（已自然包含周期验证耗时），
  // 其次用首尾 train 指标点，再回退到 it_per_sec 或整体 elapsed/step。
  if (trainPts.length >= 2) {
    const windowPts = trainPts.slice(-6)
    const wFirst = windowPts[0]
    const wLast = windowPts[windowPts.length - 1]
    const wDeltaStep = wLast.step - wFirst.step
    const wDeltaTs = (wLast.ts ?? 0) - (wFirst.ts ?? 0)
    if (wDeltaStep > 0 && wDeltaTs > 0) {
      secPerStep = wDeltaTs / wDeltaStep
    } else {
      const aFirst = trainPts[0]
      const aLast = trainPts[trainPts.length - 1]
      const aDeltaStep = aLast.step - aFirst.step
      const aDeltaTs = (aLast.ts ?? 0) - (aFirst.ts ?? 0)
      if (aDeltaStep > 0 && aDeltaTs > 0) {
        secPerStep = aDeltaTs / aDeltaStep
      }
    }
  }
  if (secPerStep <= 0 && latestPt?.it_per_sec && latestPt.it_per_sec > 0) {
    secPerStep = 1 / latestPt.it_per_sec
  }
  if (secPerStep <= 0 && isRunActive && currentStep > 0 && elapsedSec > 0) {
    secPerStep = elapsedSec / currentStep
  }

  let remainingSec: number | null = null
  let etaTs: number | null = null
  if (isRunActive && totalIters > 0 && currentStep > 0 && currentStep < totalIters && secPerStep > 0) {
    const sinceLast =
      latestPt?.ts && latestPt.ts > 0 ? Math.max(0, nowSec.value - latestPt.ts) : 0
    remainingSec = Math.max(0, (totalIters - currentStep) * secPerStep - sinceLast)
    etaTs = nowSec.value + remainingSec
  }

  return {
    status: run.status,
    currentStep,
    totalIters,
    pct,
    elapsedSec,
    secPerStep,
    remainingSec,
    etaTs,
  }
})

const lastTrainTaskId = ref('')
const runTaskIdMap = ref<Record<string, string>>({})
const isStartingTrain = ref(false)
let pendingTrainTaskId = ''

watch(
  () => tasksStore.activeTask,
  (active) => {
    if (active?.kind === 'train') {
      lastTrainTaskId.value = active.id
      if (isStartingTrain.value) {
        pendingTrainTaskId = active.id
      }
    }
  },
  { immediate: true },
)

const displayLogs = computed(() => {
  if (selectedRunId.value) {
    const mappedTaskId = runTaskIdMap.value[selectedRunId.value]
    if (mappedTaskId) {
      return tasksStore.logsByTask[mappedTaskId] ?? []
    }
    if (
      !isStartingTrain.value &&
      tasksStore.activeTask?.kind === 'train' &&
      selectedRunId.value === trainStore.activeRunId &&
      lastTrainTaskId.value
    ) {
      return tasksStore.logsByTask[lastTrainTaskId.value] ?? []
    }
    return []
  }
  if (tasksStore.activeTask?.kind === 'train') {
    return tasksStore.logsByTask[tasksStore.activeTask.id] ?? []
  }
  if (lastTrainTaskId.value) {
    return tasksStore.logsByTask[lastTrainTaskId.value] ?? []
  }
  return []
})

const resumeCheckpoints = computed(() => {
  const run = resumeModalRun.value
  if (!run) return []
  const adapter = trainStore.adapters.find((a) => a.run_id === run.id)
  return adapter?.checkpoints ?? []
})

function modelNameById(id: string): string {
  return modelsStore.localModels.find((m) => m.id === id)?.repo_id || id || '—'
}

function datasetNameById(id: string): string {
  return datasetsStore.datasets.find((d) => d.id === id)?.name || id || '—'
}

function scheduleEstimate(): void {
  if (suppressEstimateWatch || !form.value.base_model_id) return
  if (estTimer !== null) window.clearTimeout(estTimer)
  // torch 后端估算会触发 env.Detect，采用更长防抖避免滑块/输入连续改动造成重复探测。
  const delayMs = envStore.isTorch ? 420 : 260
  estTimer = window.setTimeout(() => {
    void trainStore.estimateMemory({ ...form.value })
  }, delayMs)
}

watch(
  () => [
    form.value.base_model_id,
    form.value.mode,
    form.value.dtype,
    form.value.batch_size,
    form.value.max_seq_length,
    form.value.num_layers,
    form.value.lora_rank,
    form.value.grad_checkpoint,
  ],
  scheduleEstimate,
)

onMounted(async () => {
  clockTimer = window.setInterval(() => {
    nowSec.value = Math.floor(Date.now() / 1000)
  }, 1000)
  await Promise.all([
    modelsStore.scanAndList(),
    datasetsStore.loadDatasets(),
    trainStore.loadRuns(),
    trainStore.loadAdapters(),
  ])

  const intent = workbench.consumeTrainIntent()
  if (intent?.baseModelId) form.value.base_model_id = intent.baseModelId
  if (intent?.datasetId) form.value.dataset_id = intent.datasetId
  if (intent?.parentRunId) {
    form.value.parent_run_id = intent.parentRunId
    form.value.parent_checkpoint = intent.parentCheckpoint || ''
    form.value.name = intent.runName || `续训-${Date.now().toString().slice(-4)}`
  }

  if (!form.value.base_model_id && modelsStore.localModels.length > 0) {
    form.value.base_model_id = modelsStore.localModels[0].id
  }
  if (!form.value.dataset_id && datasetsStore.datasets.length > 0) {
    form.value.dataset_id = datasetsStore.datasets[0].id
  }

  if (trainStore.activeRunId) {
    selectedRunId.value = trainStore.activeRunId
    await trainStore.loadMetrics(trainStore.activeRunId)
  } else if (trainStore.runs.length > 0) {
    selectedRunId.value = trainStore.runs[0].id
    await trainStore.loadMetrics(trainStore.runs[0].id)
  }

  if (form.value.base_model_id) {
    if (intent?.parentRunId) {
      await trainStore.estimateMemory({ ...form.value })
    } else {
      await applyPreset(activePreset.value)
    }
  }
})

onUnmounted(() => {
  if (estTimer !== null) {
    window.clearTimeout(estTimer)
    estTimer = null
  }
  if (clockTimer !== null) {
    window.clearInterval(clockTimer)
    clockTimer = null
  }
})

async function applyPreset(preset: 'conservative' | 'balanced' | 'quality'): Promise<void> {
  activePreset.value = preset
  if (!form.value.base_model_id) return
  if (estTimer !== null) {
    window.clearTimeout(estTimer)
    estTimer = null
  }
  const prevName = form.value.name
  const prevParentRun = form.value.parent_run_id
  const prevParentCkpt = form.value.parent_checkpoint
  const cfg = await trainStore.recommendPreset(
    preset,
    form.value.base_model_id,
    form.value.dataset_id,
  )
  if (cfg) {
    const nextProvider = envStore.isTorch ? envStore.provider || cfg.provider : cfg.provider
    let nextMode = cfg.mode
    if (nextMode === 'qlora' && !canQLoRA.value) {
      nextMode = 'lora'
    } else if (nextMode === 'dora' && !canDoRA.value) {
      nextMode = 'lora'
    }
    let nextDtype = cfg.dtype || ''
    if (nextDtype === 'bf16' && !canBF16.value) {
      nextDtype = ''
    } else if (nextDtype === 'fp16' && !canFP16.value) {
      nextDtype = ''
    }
    const adjusted =
      nextMode !== cfg.mode ||
      nextDtype !== (cfg.dtype || '') ||
      nextProvider !== cfg.provider

    suppressEstimateWatch = true
    form.value = {
      ...cfg,
      name: prevName || cfg.name,
      parent_run_id: prevParentRun,
      parent_checkpoint: prevParentCkpt,
      mode: nextMode,
      provider: nextProvider,
      dtype: nextDtype,
    }
    if (adjusted) {
      await trainStore.estimateMemory({ ...form.value })
    }
    window.setTimeout(() => {
      suppressEstimateWatch = false
    }, 0)
  }
}

async function handleStartTrain(): Promise<void> {
  if (!form.value.base_model_id || !form.value.dataset_id) {
    workbench.notify('请先选择基座模型与训练数据集', 'warn')
    return
  }
  if (isMLXModelOnTorch.value) {
    workbench.notify('该模型为 macOS MLX 格式（仅 macOS MLX 可训练），请改选 Hugging Face 模型', 'err')
    return
  }
  if (isCurrentModeDisabled.value) {
    workbench.notify(qloraDisabledReason.value || doraDisabledReason.value || '当前微调方法不受支持', 'warn')
    return
  }
  const payload: RunConfig = {
    ...form.value,
    provider: envStore.isTorch ? envStore.provider || form.value.provider : form.value.provider,
    name: form.value.name.trim() || `训练-${new Date().toLocaleTimeString('zh-CN', { hour12: false }).replace(/:/g, '')}`,
  }
  isStartingTrain.value = true
  pendingTrainTaskId = ''
  try {
    const runId = await trainStore.startTrain(payload)
    if (runId) {
      selectedRunId.value = runId
      const tid =
        pendingTrainTaskId ||
        (tasksStore.activeTask?.kind === 'train' ? tasksStore.activeTask.id : '')
      if (tid) {
        lastTrainTaskId.value = tid
        if (!runTaskIdMap.value[runId]) {
          runTaskIdMap.value = {
            ...runTaskIdMap.value,
            [runId]: tid,
          }
        }
      }
      workbench.notify('微调训练已启动', 'ok')
      return
    }
    const conflict = parseTaskConflict(trainStore.error)
    if (conflict) {
      trainStore.clearError()
      workbench.resolveConflict(conflict, () => handleStartTrain())
    }
  } finally {
    isStartingTrain.value = false
    pendingTrainTaskId = ''
  }
}

async function handleStopTrain(): Promise<void> {
  const ok = await trainStore.stopTrain()
  if (ok) {
    workbench.notify('已发送停止训练信号', 'info')
  }
}

async function viewRun(run: TrainingRunRecord): Promise<void> {
  selectedRunId.value = run.id
  await trainStore.loadMetrics(run.id)
}

function openResumeModal(run: TrainingRunRecord): void {
  resumeModalRun.value = run
  const adapter = trainStore.adapters.find((a) => a.run_id === run.id)
  resumeCheckpoint.value = adapter?.best_checkpoint || adapter?.checkpoints?.[0]?.filename || ''
}

function applyForkedResume(): void {
  const run = resumeModalRun.value
  if (!run) return
  form.value.base_model_id = run.base_model_id
  form.value.dataset_id = run.dataset_id
  form.value.mode = run.mode || 'qlora'
  form.value.parent_run_id = run.id
  form.value.parent_checkpoint = resumeCheckpoint.value
  form.value.name = `${run.name}-续训`
  resumeModalRun.value = null
  scheduleEstimate()
  workbench.notify('已填入续训参数，点击「开始训练」将创建新任务', 'info')
}

function clearResumeSource(): void {
  form.value.parent_run_id = ''
  form.value.parent_checkpoint = ''
}

async function confirmDeleteRun(): Promise<void> {
  if (!deleteTarget.value) return
  deleting.value = true
  try {
    const ok = await trainStore.deleteRun(deleteTarget.value.id, deleteFiles.value)
    if (ok) {
      if (selectedRunId.value === deleteTarget.value.id) {
        selectedRunId.value = trainStore.runs[0]?.id ?? ''
      }
      deleteTarget.value = null
      workbench.notify('已删除训练记录', 'ok')
    }
  } finally {
    deleting.value = false
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="trainStore.error" @dismiss="trainStore.clearError()" />

    <!-- 参数配置与预设 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">微调参数配置</h3>
          <p class="section-sub">选择模型与数据集后可一键套用显存安全档位，并按需微调超参数</p>
        </div>
        <div class="page-toolbar-group">
          <div class="segmented">
            <button
              type="button"
              class="segmented-item"
              :class="{ active: activePreset === 'conservative' }"
              @click="applyPreset('conservative')"
            >
              保守档
            </button>
            <button
              type="button"
              class="segmented-item"
              :class="{ active: activePreset === 'balanced' }"
              @click="applyPreset('balanced')"
            >
              均衡档
            </button>
            <button
              type="button"
              class="segmented-item"
              :class="{ active: activePreset === 'quality' }"
              @click="applyPreset('quality')"
            >
              高质量档
            </button>
          </div>
          <button
            v-if="isTraining"
            type="button"
            class="btn btn-danger-solid"
            @click="handleStopTrain"
          >
            <Square :size="13" />
            <span>停止训练</span>
          </button>
          <button
            v-else
            type="button"
            class="btn btn-primary"
            :disabled="
              trainStore.starting ||
              !form.base_model_id ||
              !form.dataset_id ||
              isMLXModelOnTorch ||
              isCurrentModeDisabled
            "
            :title="isMLXModelOnTorch ? '仅 macOS MLX 可训练，请改选 HF 模型' : undefined"
            @click="handleStartTrain"
          >
            <Loader2 v-if="trainStore.starting" :size="14" class="spin" />
            <Play v-else :size="14" />
            <span>{{ trainStore.starting ? '正在启动…' : '开始训练' }}</span>
          </button>
        </div>
      </div>

      <div class="panel-body form-stack">
        <!-- DirectML 风险提示 -->
        <div v-if="isDirectML" class="banner banner-warn">
          <AlertTriangle :size="15" class="banner-icon" />
          <div class="banner-content">
            <strong>DirectML 训练提示：</strong>建议 0.5B–3B 小模型 LoRA，速度较慢；不支持 bitsandbytes QLoRA，且自动开启梯度检查点。
          </div>
        </div>

        <!-- Windows 下拦截 MLX 格式模型 -->
        <div v-if="isMLXModelOnTorch" class="banner banner-err">
          <AlertTriangle :size="15" class="banner-icon" />
          <div class="banner-content">
            <strong>模型格式不兼容：</strong>当前所选模型为 macOS MLX 格式（<strong>仅 macOS MLX 可训练</strong>），Windows PyTorch 后端无法直接训练，请改选 Hugging Face 格式模型。
          </div>
        </div>

        <!-- 分叉续训提示条 -->
        <div v-if="form.parent_run_id" class="banner banner-info">
          <GitFork :size="15" class="banner-icon" />
          <div class="banner-content resume-banner">
            <span>
              已启用<strong>从检查点继续训练（创建新任务）</strong>：来源任务 <code>{{ form.parent_run_id }}</code>
              <template v-if="form.parent_checkpoint"> · 检查点 <code>{{ form.parent_checkpoint }}</code></template>
            </span>
            <button type="button" class="btn btn-sm btn-ghost" @click="clearResumeSource">
              清除续训来源
            </button>
          </div>
        </div>

        <!-- 实时内存估算警告条 -->
        <div
          v-if="trainStore.memoryEstimate"
          class="banner"
          :class="{
            'banner-ok': trainStore.memoryEstimate.level === 'ok',
            'banner-warn': trainStore.memoryEstimate.level === 'warn',
            'banner-err': trainStore.memoryEstimate.level === 'danger',
          }"
        >
          <CheckCircle2 v-if="trainStore.memoryEstimate.level === 'ok'" :size="15" class="banner-icon" />
          <AlertTriangle v-else :size="15" class="banner-icon" />
          <div class="banner-content mem-banner">
            <span class="tabular-nums">
              预计峰值{{ memTermLabel }}：<strong>{{ trainStore.memoryEstimate.min_gb.toFixed(1) }} ~ {{ trainStore.memoryEstimate.max_gb.toFixed(1) }} GB</strong>
              （约占{{ envStore.isTorch ? (envStore.provider === 'cpu' ? '可用内存' : '显存预算') : '统一内存' }} {{ Math.round(trainStore.memoryEstimate.usage_ratio * 100) }}%）
            </span>
            <span>{{ trainStore.memoryEstimate.advice }}</span>
          </div>
        </div>

        <div class="form-grid-3">
          <div class="form-field">
            <label class="field-label">基座模型</label>
            <select v-model="form.base_model_id" class="select">
              <option value="" disabled>请选择本地模型</option>
              <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}{{ envStore.isTorch && m.format === 'mlx' ? '（仅 macOS MLX 可训练）' : '' }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">训练数据集</label>
            <select v-model="form.dataset_id" class="select">
              <option value="" disabled>请选择数据集</option>
              <option v-for="ds in datasetsStore.datasets" :key="ds.id" :value="ds.id">
                {{ ds.name }}（{{ ds.train_count }} 条）
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">任务名称</label>
            <input v-model="form.name" type="text" class="input" placeholder="留空自动命名" />
          </div>
        </div>

        <div class="form-grid">
          <div class="form-field">
            <label class="field-label">微调方法</label>
            <select v-model="form.mode" class="select">
              <option
                value="qlora"
                :disabled="!canQLoRA"
                :title="qloraDisabledReason || undefined"
              >
                QLoRA（{{ canQLoRA ? (envStore.isTorch ? '省显存推荐' : '省内存推荐') : '当前后端不可用' }}）
              </option>
              <option value="lora">LoRA</option>
              <option
                value="dora"
                :disabled="!canDoRA"
                :title="doraDisabledReason || undefined"
              >
                DoRA{{ canDoRA ? '' : '（当前后端不可用）' }}
              </option>
            </select>
            <span v-if="!canQLoRA || !canDoRA" class="field-hint">
              <template v-if="!canQLoRA">QLoRA：{{ qloraDisabledReason }}</template>
              <template v-if="!canQLoRA && !canDoRA">；</template>
              <template v-if="!canDoRA">DoRA：{{ doraDisabledReason }}</template>
            </span>
          </div>
          <div v-if="envStore.isTorch" class="form-field">
            <label class="field-label">计算精度（dtype）</label>
            <select v-model="form.dtype" class="select">
              <option value="">自动推荐</option>
              <option
                value="bf16"
                :disabled="!canBF16"
                :title="bf16DisabledReason || undefined"
              >
                BF16{{ canBF16 ? '' : '（不支持）' }}
              </option>
              <option
                value="fp16"
                :disabled="!canFP16"
                :title="fp16DisabledReason || undefined"
              >
                FP16{{ canFP16 ? '' : '（不支持）' }}
              </option>
              <option value="fp32">FP32</option>
            </select>
            <span v-if="!canBF16" class="field-hint">{{ bf16DisabledReason }}</span>
            <span v-else-if="!canFP16" class="field-hint">{{ fp16DisabledReason }}</span>
          </div>
          <div class="form-field">
            <label class="field-label">迭代步数（iters）</label>
            <input v-model.number="form.iters" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">批大小（batch_size）</label>
            <input v-model.number="form.batch_size" type="number" min="1" max="32" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">学习率（learning_rate）</label>
            <input v-model.number="form.learning_rate" type="number" step="0.00001" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">最大长度（max_seq_length）</label>
            <input v-model.number="form.max_seq_length" type="number" min="128" step="128" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">微调层数（num_layers）</label>
            <input v-model.number="form.num_layers" type="number" min="-1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">LoRA Rank</label>
            <input v-model.number="form.lora_rank" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">LoRA Scale</label>
            <input v-model.number="form.lora_scale" type="number" step="0.5" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">Dropout</label>
            <input v-model.number="form.lora_dropout" type="number" min="0" max="0.9" step="0.01" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">报告间隔（steps_per_report）</label>
            <input v-model.number="form.steps_per_report" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">验证间隔（steps_per_eval）</label>
            <input v-model.number="form.steps_per_eval" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">保存频率（save_every）</label>
            <input v-model.number="form.save_every" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">验证批数（val_batches）</label>
            <input v-model.number="form.val_batches" type="number" min="1" class="input tabular-nums" />
          </div>
          <div class="form-field">
            <label class="field-label">随机种子（seed）</label>
            <input v-model.number="form.seed" type="number" class="input tabular-nums" />
          </div>
        </div>

        <div class="toggle-row">
          <label class="checkbox-label">
            <input v-model="form.grad_checkpoint" type="checkbox" />
            <span>启用梯度检查点（grad_checkpoint，显著降低内存峰值）</span>
          </label>
          <label class="checkbox-label">
            <input v-model="form.mask_prompt" type="checkbox" />
            <span>屏蔽提示词损失（mask_prompt，仅计算助手回复损失）</span>
          </label>
        </div>
      </div>
    </section>

    <!-- 实时指标与曲线 -->
    <section class="panel">
      <div class="panel-header">
        <div class="header-with-icon">
          <LineChart :size="15" />
          <div>
            <h3 class="section-title">训练监控与 Loss 曲线</h3>
            <p class="section-sub">鼠标悬停曲线可查看具体 Step、Loss、学习率与吞吐速度</p>
          </div>
        </div>
        <span v-if="isTraining" class="badge badge-accent">
          <Flame :size="11" />
          正在训练中
        </span>
      </div>
      <div class="panel-body form-stack">
        <div v-if="trainProgress" class="eta-panel">
          <div class="eta-head">
            <div class="eta-left tabular-nums">
              <strong v-if="trainProgress.totalIters > 0">
                进度 {{ trainProgress.currentStep }} / {{ trainProgress.totalIters }} 步（{{ trainProgress.pct.toFixed(1) }}%）
              </strong>
              <strong v-else>
                当前 {{ trainProgress.currentStep }} 步
              </strong>
              <span class="eta-sep">·</span>
              <span>{{ trainProgress.status === 'running' ? '已耗时' : '总耗时' }} {{ formatDuration(trainProgress.elapsedSec) }}</span>
              <template v-if="trainProgress.secPerStep > 0">
                <span class="eta-sep">·</span>
                <span>{{ trainProgress.secPerStep.toFixed(2) }} 秒/步</span>
              </template>
            </div>
            <div class="eta-right tabular-nums">
              <template v-if="trainProgress.status === 'running' && trainProgress.remainingSec !== null">
                <span class="eta-label">预计剩余</span>
                <strong class="eta-value">{{ formatDuration(trainProgress.remainingSec) }}</strong>
                <span v-if="trainProgress.etaTs" class="eta-clock">（预计 {{ formatClockETA(trainProgress.etaTs) }} 完成）</span>
              </template>
              <span v-else-if="trainProgress.status === 'running'" class="field-hint">
                等待首个训练指标以估算剩余时间…
              </span>
              <span v-else class="field-hint">
                {{ formatRunStatus(trainProgress.status) }}
              </span>
            </div>
          </div>
          <div v-if="trainProgress.totalIters > 0" class="progress-track">
            <div
              class="progress-fill"
              :class="trainProgress.status === 'failed' ? 'err' : trainProgress.status === 'completed' ? 'ok' : ''"
              :style="{ width: `${trainProgress.pct}%` }"
            />
          </div>
        </div>

        <div class="kpi-strip">
          <div class="kpi-card">
            <div class="kpi-label">最新步数</div>
            <div class="kpi-value" :class="{ 'kpi-sm': trainProgress && trainProgress.totalIters > 0 }">
              {{
                trainProgress && trainProgress.totalIters > 0
                  ? `${latestTrainPoint?.step ?? 0} / ${trainProgress.totalIters}`
                  : (latestTrainPoint?.step ?? 0)
              }}
            </div>
          </div>
          <div class="kpi-card" title="训练集（练习题）上的交叉熵误差，越低越贴合标准答案；例如 2.4 相当于猜下一个词时平均约 11 个候选词差不多靠谱">
            <div class="kpi-label">训练 Loss</div>
            <div class="kpi-value">
              {{ latestTrainPoint ? latestTrainPoint.loss.toFixed(4) : '—' }}
            </div>
            <div v-if="latestTrainPoint" class="kpi-sub tabular-nums">
              {{ formatPPLSub(latestTrainPoint.loss) }}
            </div>
          </div>
          <div class="kpi-card" title="验证集（未参与训练的模拟考）上的误差，更能反映泛化能力，选 checkpoint 主要看验证 Loss 最低点">
            <div class="kpi-label">验证 Loss</div>
            <div class="kpi-value">
              {{ latestValPoint ? latestValPoint.loss.toFixed(4) : '—' }}
            </div>
            <div v-if="latestValPoint" class="kpi-sub tabular-nums">
              {{ formatPPLSub(latestValPoint.loss) }}
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">当前学习率</div>
            <div class="kpi-value kpi-sm">
              {{ latestTrainPoint?.lr ? formatLR(latestTrainPoint.lr) : '—' }}
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">训练速度</div>
            <div class="kpi-value kpi-sm">
              {{ latestTrainPoint?.tok_per_sec ? `${latestTrainPoint.tok_per_sec.toFixed(0)} tok/s` : '—' }}
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">峰值{{ memTermLabel }}</div>
            <div class="kpi-value kpi-sm">
              {{ latestTrainPoint?.peak_mem_gb ? `${latestTrainPoint.peak_mem_gb.toFixed(2)} GB` : '—' }}
            </div>
          </div>
        </div>

        <LossChart :points="displayMetrics" :height="230" />

        <details class="loss-help">
          <summary>怎么看 Loss 数值与两条曲线？</summary>
          <div class="loss-help-body">
            <div><strong>Loss（损失值）</strong>：衡量模型预测与标准答案的差距，<strong>越低越好</strong>；<code>困惑度 ≈ e^Loss</code> 可理解为“猜下一个词时平均觉得几个词靠谱”（如 <code>2.4 → ≈ 11 词</code>，猜中概率约 9%）。</div>
            <div><strong>训练损失（蓝线）/ 验证损失（灰虚线）</strong>：分别对应训练集（练习题）与未参与训练的验证集（模拟考）；图例括号内数字是<strong>已记录点数</strong>，选模型主要看验证损失最低点。</div>
            <div><strong>常见参考区间</strong>：<code>&gt; 3.0</code> 未学透或风格差异大 · <code>2.0–2.6</code> 开放式中文问答正常 · <code>1.0–1.8</code> 回答模板/风格较集中 · <code>&lt; 0.5</code> 警惕死记硬背过拟合。</div>
            <div><strong>曲线判读</strong>：两条一起降＝健康学习 · 蓝降灰翘＝过拟合（选验证损失最低的 checkpoint） · 双线走平＝基本收敛。</div>
          </div>
        </details>

        <LogPanel
          :logs="displayLogs"
          title="训练实时日志"
          :empty-text="
            envStore.isTorch
              ? '启动训练任务后，torch_train_helper.py 输出日志将在此实时滚动。'
              : '启动训练任务后，mlx_lm.lora 输出日志将在此实时滚动。'
          "
          max-height="220px"
        />
      </div>
    </section>

    <!-- 训练历史记录 -->
    <section class="panel">
      <div class="panel-header">
        <div class="header-with-icon">
          <History :size="15" />
          <div>
            <h3 class="section-title">历史训练任务</h3>
            <p class="section-sub">支持回看曲线与「从检查点继续训练（创建新任务）」</p>
          </div>
        </div>
      </div>

      <div v-if="trainStore.runs.length === 0" class="empty-state">
        <div class="empty-state-icon"><Flame :size="18" /></div>
        <h4 class="empty-state-title">暂无训练记录</h4>
        <p class="empty-state-desc">配置好基座模型和数据集后，点击右上角「开始训练」。</p>
      </div>

      <div v-else class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>任务名称</th>
              <th>模式</th>
              <th>基座 / 数据集</th>
              <th>状态</th>
              <th>最佳 Val Loss</th>
              <th>最终 Train Loss</th>
              <th>开始时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="run in trainStore.runs"
              :key="run.id"
              :class="{ 'row-selected': run.id === selectedRunId }"
            >
              <td>
                <div class="run-name">{{ run.name }}</div>
                <div v-if="run.parent_run_id" class="field-hint">
                  分叉自 {{ run.parent_run_id }}
                </div>
              </td>
              <td><span class="badge badge-neutral">{{ formatTrainMode(run.mode) }}</span></td>
              <td>
                <div class="field-text">{{ modelNameById(run.base_model_id) }}</div>
                <div class="field-hint">{{ datasetNameById(run.dataset_id) }}</div>
              </td>
              <td>
                <span class="badge" :class="`badge-${runStatusTone(run.status)}`">
                  {{ formatRunStatus(run.status) }}
                </span>
              </td>
              <td class="tabular-nums">
                {{ run.best_val_loss !== undefined ? run.best_val_loss.toFixed(4) : '—' }}
              </td>
              <td class="tabular-nums">
                {{ run.final_train_loss !== undefined ? run.final_train_loss.toFixed(4) : '—' }}
              </td>
              <td class="tabular-nums field-hint">{{ formatTime(run.started_at) }}</td>
              <td>
                <div class="cell-actions">
                  <button type="button" class="btn btn-sm btn-secondary" @click="viewRun(run)">
                    查看曲线
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-soft"
                    title="从检查点继续训练（创建新任务）"
                    @click="openResumeModal(run)"
                  >
                    <GitFork :size="12" />
                    <span>继续训练</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost danger-icon"
                    title="删除记录"
                    @click="deleteTarget = run; deleteFiles = true"
                  >
                    <Trash2 :size="13" />
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 从检查点继续训练弹窗 -->
    <div v-if="resumeModalRun" class="modal-backdrop" @click.self="resumeModalRun = null">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">从检查点继续训练（创建新任务）</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="resumeModalRun = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="banner banner-info">
            <div class="banner-content">
              本次续训将以 <strong>{{ resumeModalRun.name }}</strong> 的检查点作为初始权重并创建全新训练任务，原任务记录与检查点不会被覆盖。
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">选择起点检查点</label>
            <select v-model="resumeCheckpoint" class="select">
              <option value="">
                {{ envStore.isTorch ? '默认使用最终权重（PEFT Adapter）' : '默认使用最终权重（adapters.safetensors）' }}
              </option>
              <option
                v-for="ckpt in resumeCheckpoints"
                :key="ckpt.filename"
                :value="ckpt.filename"
              >
                {{ ckpt.filename }}（步数 {{ ckpt.step }}）
              </option>
            </select>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="resumeModalRun = null">取消</button>
          <button type="button" class="btn btn-primary" @click="applyForkedResume">
            填入训练表单
          </button>
        </div>
      </div>
    </div>

    <!-- 删除训练记录确认弹窗 -->
    <div v-if="deleteTarget" class="modal-backdrop" @click.self="!deleting && (deleteTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除训练记录</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">确定删除训练任务 <strong>{{ deleteTarget.name }}</strong> 吗？</p>
          <label class="checkbox-label">
            <input v-model="deleteFiles" type="checkbox" />
            <span>同时删除磁盘上的 Adapter 与日志产物目录</span>
          </label>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteTarget = null">取消</button>
          <button type="button" class="btn btn-danger-solid" :disabled="deleting" @click="confirmDeleteRun">
            确认删除
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.form-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.resume-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.mem-banner {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.toggle-row {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
  padding: 10px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.header-with-icon {
  display: flex;
  align-items: center;
  gap: 8px;
}

.kpi-sm {
  font-size: 13.5px;
}

.run-name {
  font-weight: 600;
  color: var(--text-primary);
}

.field-text {
  font-size: 12.5px;
  color: var(--text-primary);
}

.row-selected {
  background: var(--accent-soft) !important;
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.confirm-text {
  margin: 0;
  font-size: 13px;
}

.eta-panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.eta-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 12.5px;
  color: var(--text-secondary);
}

.eta-left,
.eta-right {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.eta-left strong {
  color: var(--text-primary);
}

.eta-sep {
  color: #b4bcc8;
}

.eta-label {
  color: var(--text-secondary);
}

.eta-value {
  color: var(--accent-text);
  font-size: 13px;
}

.eta-clock {
  color: var(--text-secondary);
  font-size: 12px;
}

.loss-help {
  border: 1px solid var(--border-default);
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  font-size: 12px;
  color: var(--text-secondary);
}

.loss-help summary {
  padding: 7px 12px;
  cursor: pointer;
  user-select: none;
  font-weight: 500;
  color: var(--text-primary);
}

.loss-help-body {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 0 12px 10px;
  line-height: 1.55;
}

.loss-help-body strong {
  color: var(--text-primary);
}

.loss-help-body code {
  padding: 0 4px;
  border-radius: 4px;
  background: #ebeff5;
  color: var(--accent-text);
  font-size: 11px;
}
</style>
