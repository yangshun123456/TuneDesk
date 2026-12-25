<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Download,
  FileDown,
  FolderOpen,
  HardDrive,
  Loader2,
  Play,
  Terminal,
  Wrench,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import {
  basenamePath,
  formatBytes,
  formatExportRoute,
  formatExportStatus,
  formatTime,
} from '@/lib/format'
import {
  EVENTS,
  onEvent,
  parseTaskConflict,
  wailsApi,
  type ExportJobRecord,
  type ExportRequest,
  type LogLine,
  type TaskLogEventPayload,
} from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useTasksStore } from '@/stores/tasks'
import { useTrainStore } from '@/stores/train'

const appStore = useAppStore()
const envStore = useEnvStore()
const modelsStore = useModelsStore()
const trainStore = useTrainStore()
const tasksStore = useTasksStore()
const workbench = useWorkbench()

const form = ref<ExportRequest>({
  base_model_id: '',
  adapter_id: '',
  checkpoint: '',
  target: 'q4_k_m',
  output_name: '',
  output_dir: '',
  cleanup_temp: true,
})

const exporting = ref(false)
const lastExportTaskId = ref('')
const installLogs = ref<LogLine[]>([])
const customLlamaDir = ref('')

// Ollama Modelfile 弹窗
const ollamaJob = ref<ExportJobRecord | null>(null)
const ollamaModelName = ref('')
const ollamaModelType = ref('')
const ollamaSystemPrompt = ref('')
const modelfilePath = ref('')
const ollamaBusy = ref(false)

let planTimer: number | null = null
let unsubEnvLog: (() => void) | null = null

const targetOptions = [
  { value: 'f16', label: 'F16', desc: '无损半精度（体积最大）' },
  { value: 'q8_0', label: 'Q8_0', desc: '8-bit 高质量量化' },
  { value: 'q5_k_m', label: 'Q5_K_M', desc: '5-bit 均衡推荐' },
  { value: 'q4_k_m', label: 'Q4_K_M', desc: '4-bit 通用首选' },
  { value: 'q4_0', label: 'Q4_0', desc: '4-bit 极速轻量' },
]

const selectedAdapter = computed(() =>
  trainStore.adapters.find((a) => a.id === form.value.adapter_id) ?? null,
)

const isExportRunning = computed(
  () => exporting.value || tasksStore.activeTask?.kind === 'export_gguf',
)

const exportLogs = computed(() => {
  if (tasksStore.activeTask?.kind === 'export_gguf') {
    return tasksStore.logsByTask[tasksStore.activeTask.id] ?? []
  }
  if (lastExportTaskId.value) {
    return tasksStore.logsByTask[lastExportTaskId.value] ?? []
  }
  return []
})

const missingLlama = computed(
  () => Boolean(trainStore.exportPlan?.needs_llama_cpp && !envStore.llamaReady),
)
const missingGGUFVenv = computed(
  () => Boolean(trainStore.exportPlan?.needs_gguf_venv && !envStore.ggufReady),
)

const diskInsufficient = computed(() => {
  const plan = trainStore.exportPlan
  if (!plan || !appStore.sysStats) return false
  return plan.peak_disk_bytes > appStore.sysStats.free_disk_bytes
})

function schedulePlan(): void {
  if (!form.value.base_model_id) return
  if (planTimer !== null) window.clearTimeout(planTimer)
  planTimer = window.setTimeout(() => {
    void trainStore.previewExportPlan({ ...form.value })
  }, 240)
}

watch(
  () => [
    form.value.base_model_id,
    form.value.adapter_id,
    form.value.checkpoint,
    form.value.target,
  ],
  schedulePlan,
)

watch(
  () => tasksStore.activeTask,
  (active) => {
    if (active?.kind === 'export_gguf') {
      lastExportTaskId.value = active.id
    }
  },
  { immediate: true },
)

watch(
  () => form.value.adapter_id,
  () => {
    if (!selectedAdapter.value) {
      form.value.checkpoint = ''
    } else if (
      form.value.checkpoint &&
      !selectedAdapter.value.checkpoints?.some((c) => c.filename === form.value.checkpoint)
    ) {
      form.value.checkpoint = selectedAdapter.value.best_checkpoint || ''
    }
  },
)

onMounted(async () => {
  unsubEnvLog = onEvent<TaskLogEventPayload>(EVENTS.TASK_LOG, (ev) => {
    if (ev.kind === 'env_install' && ev.payload) {
      installLogs.value = [...installLogs.value.slice(-1999), ev.payload]
    }
  })

  await Promise.all([
    modelsStore.scanAndList(),
    trainStore.loadAdapters(),
    trainStore.loadExportJobs(),
    envStore.detect(),
  ])

  const intent = workbench.consumeExportIntent()
  if (intent?.baseModelId) form.value.base_model_id = intent.baseModelId
  if (intent?.adapterId) form.value.adapter_id = intent.adapterId
  if (intent?.checkpoint) form.value.checkpoint = intent.checkpoint

  if (!form.value.base_model_id && modelsStore.localModels.length > 0) {
    form.value.base_model_id = modelsStore.localModels[0].id
  }
  customLlamaDir.value = appStore.settings?.custom_llama_cpp_dir || ''
  if (form.value.base_model_id) {
    await trainStore.previewExportPlan({ ...form.value })
  }
})

onUnmounted(() => {
  if (planTimer !== null) {
    window.clearTimeout(planTimer)
    planTimer = null
  }
  if (unsubEnvLog) {
    unsubEnvLog()
    unsubEnvLog = null
  }
})

async function pickOutputDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择 GGUF 导出目录')
    if (dir) form.value.output_dir = dir
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择输出目录失败', 'err')
  }
}

async function pickLlamaDirAndSave(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择 llama.cpp 安装或源码目录')
    if (!dir) return
    if (appStore.settings) {
      const ok = await appStore.saveSettings({
        ...appStore.settings,
        custom_llama_cpp_dir: dir,
      })
      if (!ok) {
        return
      }
    }
    customLlamaDir.value = dir
    await envStore.detect()
    schedulePlan()
    workbench.notify('已更新 llama.cpp 路径并重新检测', 'ok')
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '设置 llama.cpp 路径失败', 'err')
  }
}

async function handleDownloadGGUFScript(): Promise<void> {
  const outPath = await envStore.downloadGGUFScript()
  if (outPath) {
    workbench.notify(`已下载 convert_hf_to_gguf.py：${outPath}`, 'ok')
    schedulePlan()
  }
}

async function handleInstallGGUFVenv(): Promise<void> {
  installLogs.value = []
  const mirror = appStore.settings?.pypi_mirror || ''
  const scriptPath = envStore.status?.convert_script_path || ''
  const ok = await envStore.installGGUF(mirror, scriptPath)
  if (ok) {
    workbench.notify('gguf-venv 转换依赖安装完成', 'ok')
    schedulePlan()
  }
}

async function handleStartExport(): Promise<void> {
  if (!form.value.base_model_id) {
    workbench.notify('请先选择待导出的模型', 'warn')
    return
  }
  exporting.value = true
  try {
    const jobId = await trainStore.startExport({
      ...form.value,
      output_name: form.value.output_name.trim(),
      output_dir: form.value.output_dir.trim(),
    })
    if (jobId) {
      if (tasksStore.activeTask?.kind === 'export_gguf') {
        lastExportTaskId.value = tasksStore.activeTask.id
      }
      workbench.notify('已启动 GGUF 导出任务', 'ok')
      return
    }
    const conflict = parseTaskConflict(trainStore.error)
    if (conflict) {
      trainStore.clearError()
      workbench.resolveConflict(conflict, () => handleStartExport())
    }
  } finally {
    exporting.value = false
  }
}

async function handleReveal(path: string): Promise<void> {
  try {
    await wailsApi.revealInFinder(path)
  } catch (err) {
    workbench.notify(
      err instanceof Error
        ? err.message
        : envStore.isTorch
          ? '无法打开资源管理器'
          : '无法打开访达',
      'err',
    )
  }
}

function openOllamaModal(job: ExportJobRecord): void {
  ollamaJob.value = job
  const fileBase = basenamePath(job.output_path).replace(/\.gguf$/i, '') || 'local-model'
  ollamaModelName.value = fileBase.toLowerCase().replace(/[^a-z0-9._-]+/g, '-')
  const srcModel = modelsStore.localModels.find((m) => m.id === job.source_model_id)
  ollamaModelType.value = srcModel?.model_type || ''
  ollamaSystemPrompt.value = ''
  modelfilePath.value = ''
}

async function handleWriteModelfile(): Promise<void> {
  if (!ollamaJob.value) return
  ollamaBusy.value = true
  try {
    const path = await trainStore.writeModelfile(
      ollamaJob.value.output_path,
      ollamaModelType.value.trim(),
      ollamaSystemPrompt.value.trim(),
    )
    if (path) {
      modelfilePath.value = path
      workbench.notify('已生成 Ollama Modelfile', 'ok')
    }
  } finally {
    ollamaBusy.value = false
  }
}

async function handleImportOllama(): Promise<void> {
  if (!modelfilePath.value || !ollamaModelName.value.trim()) return
  ollamaBusy.value = true
  try {
    const ok = await trainStore.importToOllama(ollamaModelName.value.trim(), modelfilePath.value)
    if (ok) {
      workbench.notify(`已导入 Ollama：${ollamaModelName.value.trim()}`, 'ok')
      ollamaJob.value = null
    }
  } finally {
    ollamaBusy.value = false
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="appStore.error" @dismiss="appStore.clearError()" />
    <ErrorCard :error="trainStore.error" @dismiss="trainStore.clearError()" />
    <ErrorCard :error="envStore.error" @dismiss="envStore.clearError()" />

    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">导出 GGUF 模型</h3>
          <p class="section-sub">支持直接导出独立模型，或将基座与 LoRA Adapter 融合后导出并量化为 GGUF</p>
        </div>
        <button
          type="button"
          class="btn btn-primary"
          :disabled="isExportRunning || !form.base_model_id"
          @click="handleStartExport"
        >
          <Loader2 v-if="isExportRunning" :size="14" class="spin" />
          <Play v-else :size="14" />
          <span>{{ isExportRunning ? '正在导出…' : '开始导出 GGUF' }}</span>
        </button>
      </div>

      <div class="panel-body form-stack">
        <div class="form-grid-3">
          <div class="form-field">
            <label class="field-label">源基座模型</label>
            <select v-model="form.base_model_id" class="select">
              <option value="" disabled>请选择本地模型</option>
              <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">附加 LoRA Adapter（可选）</label>
            <select v-model="form.adapter_id" class="select">
              <option value="">不附加，仅导出独立模型</option>
              <option v-for="a in trainStore.adapters" :key="a.id" :value="a.id">
                {{ a.name }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">检查点（可选）</label>
            <select v-model="form.checkpoint" class="select" :disabled="!selectedAdapter">
              <option value="">默认最终权重</option>
              <option
                v-for="ckpt in selectedAdapter?.checkpoints || []"
                :key="ckpt.filename"
                :value="ckpt.filename"
              >
                {{ ckpt.filename }}
              </option>
            </select>
          </div>
        </div>

        <div class="form-field">
          <label class="field-label">目标量化格式</label>
          <div class="format-grid">
            <button
              v-for="opt in targetOptions"
              :key="opt.value"
              type="button"
              class="format-card"
              :class="{ active: form.target === opt.value }"
              @click="form.target = opt.value"
            >
              <span class="format-name">{{ opt.label }}</span>
              <span class="format-desc">{{ opt.desc }}</span>
            </button>
          </div>
        </div>

        <div class="form-grid-2">
          <div class="form-field">
            <label class="field-label">输出文件名（可选，自动补 .gguf）</label>
            <input v-model="form.output_name" type="text" class="input" placeholder="留空则按模型与格式自动命名" />
          </div>
          <div class="form-field">
            <label class="field-label">输出目录（留空写入默认产物目录）</label>
            <div class="input-row">
              <input v-model="form.output_dir" type="text" class="input font-mono" placeholder="默认自动创建" />
              <button type="button" class="btn btn-secondary" @click="pickOutputDir">浏览</button>
            </div>
          </div>
        </div>

        <label class="checkbox-label">
          <input v-model="form.cleanup_temp" type="checkbox" />
          <span>导出完成后自动清理临时融合与中间 F16 文件（默认开启，节省磁盘空间）</span>
        </label>

        <!-- 自动路径判定与峰值空间预检卡片 -->
        <div v-if="trainStore.exportPlan" class="plan-card">
          <div class="plan-head">
            <div class="plan-route">
              <span class="field-label">自动判定导出链路：</span>
              <span
                class="badge"
                :class="
                  !envStore.isTorch && trainStore.exportPlan.route === 'native_f16'
                    ? 'badge-ok'
                    : 'badge-accent'
                "
              >
                {{
                  envStore.isTorch
                    ? 'llama.cpp 转换+量化'
                    : formatExportRoute(trainStore.exportPlan.route)
                }}
              </span>
              <span v-if="trainStore.exportPlan.needs_dequantize" class="badge badge-warn">
                含反量化步骤
              </span>
            </div>
            <span class="disk-info tabular-nums" :class="{ err: diskInsufficient }">
              <HardDrive :size="13" />
              可用空间 {{ appStore.freeDiskGB.toFixed(1) }} GB
            </span>
          </div>

          <div class="kpi-strip">
            <div class="kpi-card">
              <div class="kpi-label">临时中间体积</div>
              <div class="kpi-value kpi-sm">{{ formatBytes(trainStore.exportPlan.est_temp_bytes) }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">最终 GGUF 体积</div>
              <div class="kpi-value kpi-sm">{{ formatBytes(trainStore.exportPlan.est_final_bytes) }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">峰值磁盘需求</div>
              <div class="kpi-value kpi-sm" :class="{ 'err-text': diskInsufficient }">
                {{ formatBytes(trainStore.exportPlan.peak_disk_bytes) }}
              </div>
            </div>
          </div>

          <div
            v-for="w in trainStore.exportPlan.warnings || []"
            :key="w"
            class="banner banner-warn"
          >
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">{{ w }}</div>
          </div>
        </div>

        <!-- 缺失 llama.cpp / gguf-venv 原位引导卡片 -->
        <div v-if="missingLlama || missingGGUFVenv" class="deps-guide">
          <div class="deps-head">
            <Wrench :size="15" />
            <strong>当前导出链路缺少转换依赖，可在此直接配置</strong>
          </div>

          <div v-if="missingLlama" class="dep-row">
            <div class="dep-info">
              <div class="dep-title">缺少 llama.cpp（需要 llama-quantize 与 convert_hf_to_gguf.py）</div>
              <div v-if="envStore.isTorch" class="field-hint">
                复用 torch-venv 并自动下载 convert_hf_to_gguf.py；如导出量化格式（Q4_K_M / Q8_0 等），请同时指定包含 <code>llama-quantize.exe</code> 的 llama.cpp 目录。
              </div>
              <div v-else class="field-hint">
                可通过终端运行 <code>brew install llama.cpp</code> 或编译源码目录，然后指定本地路径。
              </div>
            </div>
            <div class="dep-actions">
              <button
                v-if="envStore.isTorch"
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="envStore.downloadingGGUFScript"
                @click="handleDownloadGGUFScript"
              >
                <Loader2 v-if="envStore.downloadingGGUFScript" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>下载 convert_hf_to_gguf.py</span>
              </button>
              <button type="button" class="btn btn-sm btn-secondary" @click="pickLlamaDirAndSave">
                指定 llama.cpp 目录
              </button>
            </div>
          </div>

          <div v-if="missingGGUFVenv" class="dep-row">
            <div class="dep-info">
              <div class="dep-title">
                {{ envStore.isTorch ? 'GGUF 转换运行环境准备' : '缺少独立 gguf-venv 转换环境' }}
              </div>
              <div v-if="envStore.isTorch" class="field-hint">
                复用 torch-venv 并自动下载 convert_hf_to_gguf.py；如需隔离环境也可手动安装 gguf-venv。
              </div>
              <div v-else class="field-hint">
                将创建独立隔离环境安装 gguf / torch / sentencepiece 等依赖，不会污染 mlx-venv 训练环境。
              </div>
            </div>
            <div class="dep-actions">
              <button
                v-if="envStore.isTorch"
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="envStore.downloadingGGUFScript"
                @click="handleDownloadGGUFScript"
              >
                <Loader2 v-if="envStore.downloadingGGUFScript" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>下载 convert_hf_to_gguf.py</span>
              </button>
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.isTorch ? 'btn-secondary' : 'btn-primary'"
                :disabled="envStore.installingGGUF"
                @click="handleInstallGGUFVenv"
              >
                <Loader2 v-if="envStore.installingGGUF" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.installingGGUF ? '正在安装…' : '一键安装 gguf-venv' }}</span>
              </button>
            </div>
          </div>

          <LogPanel
            v-if="envStore.installingGGUF || installLogs.length > 0"
            :logs="installLogs"
            title="gguf-venv 安装日志"
            max-height="190px"
            show-clear
            @clear="installLogs = []"
          />
        </div>
      </div>
    </section>

    <LogPanel
      v-if="isExportRunning || exportLogs.length > 0"
      :logs="exportLogs"
      title="GGUF 导出实时日志"
      max-height="220px"
    />

    <!-- 导出历史 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">导出历史记录</h3>
          <p class="section-sub">已完成的 GGUF 文件可一键生成 Ollama Modelfile 并尝试直接导入 Ollama</p>
        </div>
      </div>

      <div v-if="trainStore.exportJobs.length === 0" class="empty-state">
        <div class="empty-state-icon"><FileDown :size="18" /></div>
        <h4 class="empty-state-title">暂无导出记录</h4>
        <p class="empty-state-desc">选择模型与目标量化格式后点击「开始导出 GGUF」。</p>
      </div>

      <div v-else class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>目标格式</th>
              <th>输出路径</th>
              <th>状态</th>
              <th>时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="job in trainStore.exportJobs" :key="job.id">
              <td><span class="badge badge-accent">{{ job.target_format.toUpperCase() }}</span></td>
              <td>
                <div class="path-text">{{ job.output_path || '—' }}</div>
                <div v-if="job.error_summary" class="field-hint err-text">{{ job.error_summary }}</div>
              </td>
              <td>
                <span
                  class="badge"
                  :class="{
                    'badge-ok': job.status === 'completed',
                    'badge-accent': job.status === 'running',
                    'badge-warn': job.status === 'stopped',
                    'badge-err': job.status === 'failed',
                  }"
                >
                  {{ formatExportStatus(job.status) }}
                </span>
              </td>
              <td class="tabular-nums field-hint">{{ formatTime(job.created_at) }}</td>
              <td>
                <div class="cell-actions">
                  <button
                    v-if="job.status === 'completed' && job.output_path"
                    type="button"
                    class="btn btn-sm btn-soft"
                    @click="openOllamaModal(job)"
                  >
                    <Box :size="12" />
                    <span>导入 Ollama</span>
                  </button>
                  <button
                    v-if="job.output_path"
                    type="button"
                    class="btn btn-sm btn-ghost"
                    :title="envStore.isTorch ? '在资源管理器中显示' : '在访达中显示'"
                    @click="handleReveal(job.output_path)"
                  >
                    <FolderOpen :size="13" />
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 生成 Ollama Modelfile / 导入弹窗 -->
    <div v-if="ollamaJob" class="modal-backdrop" @click.self="!ollamaBusy && (ollamaJob = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <div class="header-with-icon">
            <Terminal :size="15" />
            <h3 class="modal-title">生成 Ollama Modelfile 与导入</h3>
          </div>
          <button type="button" class="btn btn-ghost btn-icon" @click="ollamaJob = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">GGUF 文件路径</label>
            <div class="path-text mono-box">{{ ollamaJob.output_path }}</div>
          </div>
          <div class="form-grid-2">
            <div class="form-field">
              <label class="field-label">Ollama 模型名称</label>
              <input v-model="ollamaModelName" type="text" class="input" placeholder="例如 my-qwen-ft" />
            </div>
            <div class="form-field">
              <label class="field-label">模型模板类型提示（可选）</label>
              <input v-model="ollamaModelType" type="text" class="input" placeholder="如 qwen2 / llama" />
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">默认系统提示词（可选）</label>
            <textarea v-model="ollamaSystemPrompt" class="textarea" rows="2" placeholder="写入 Modelfile 的 SYSTEM 指令" />
          </div>

          <div v-if="modelfilePath" class="banner banner-ok">
            <CheckCircle2 :size="15" class="banner-icon" />
            <div class="banner-content">
              已生成 Modelfile：<span class="path-text">{{ modelfilePath }}</span>
            </div>
          </div>

          <div v-if="!envStore.status?.ollama_path" class="banner banner-warn">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">
              未检测到本地 <code>ollama</code> 命令，仍可生成 <code>Modelfile</code> 后手动执行 <code>ollama create</code>。
            </div>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="ollamaJob = null">关闭</button>
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="ollamaBusy"
            @click="handleWriteModelfile"
          >
            {{ modelfilePath ? '重新生成 Modelfile' : '生成 Modelfile' }}
          </button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="ollamaBusy || !modelfilePath || !ollamaModelName.trim() || !envStore.status?.ollama_path"
            @click="handleImportOllama"
          >
            <Loader2 v-if="ollamaBusy" :size="14" class="spin" />
            <span>执行 ollama create</span>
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

.format-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 8px;
}

.format-card {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
  padding: 10px 11px;
  border-radius: var(--radius-control);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
  cursor: pointer;
  text-align: left;
}

.format-card.active {
  background: var(--accent-soft);
  border-color: var(--accent);
}

.format-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.format-desc {
  font-size: 11px;
  color: var(--text-secondary);
}

.plan-card {
  padding: 13px 14px;
  border-radius: var(--radius-panel);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.plan-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.plan-route {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.disk-info {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: var(--text-secondary);
}

.disk-info.err {
  color: var(--status-err);
  font-weight: 600;
}

.kpi-sm {
  font-size: 14px;
}

.err-text {
  color: var(--status-err);
}

.deps-guide {
  padding: 13px 14px;
  border-radius: var(--radius-panel);
  border: 1px solid #f4d88c;
  background: #fffbeb;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.deps-head {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  color: var(--status-warn);
}

.dep-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 11px;
  border-radius: var(--radius-control);
  background: rgba(255, 255, 255, 0.88);
  border: 1px solid #f2e2b3;
  flex-wrap: wrap;
}

.dep-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.dep-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.header-with-icon {
  display: flex;
  align-items: center;
  gap: 7px;
}
</style>
