<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  FileUp,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import { formatBytes, formatTime } from '@/lib/format'
import {
  EVENTS,
  isWailsRuntimeAvailable,
  offFileDrop,
  onEvent,
  onFileDrop,
  wailsApi,
  type ActiveTask,
  type ImportDocResult,
  type KBBase,
  type KBDocument,
  type LogLine,
  type TaskEventPayload,
  type TaskLogEventPayload,
} from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useKBStore } from '@/stores/kb'
import { useTasksStore } from '@/stores/tasks'

const appStore = useAppStore()
const envStore = useEnvStore()
const kbStore = useKBStore()
const tasksStore = useTasksStore()
const workbench = useWorkbench()

const SUPPORTED_PATTERNS = [
  '*.txt',
  '*.md',
  '*.markdown',
  '*.csv',
  '*.json',
  '*.jsonl',
  '*.pdf',
  '*.docx',
]

// 环境安装与模型下载真实任务日志跟踪（通过 tasksStore.logsByTask[taskId] 读取）
const activeKBTaskId = ref('')
const awaitingKBTask = ref(false)
const logsExpanded = ref(false)
let unsubTaskEvent: (() => void) | null = null
let unsubTaskLog: (() => void) | null = null

// 拖拽与导入结果
const dragOver = ref(false)
const importSummary = ref<ImportDocResult | null>(null)
const backfillNote = ref<{ tone: 'ok' | 'warn'; text: string } | null>(null)

// 检索测试
const searchQuery = ref('')
const searchTopK = ref(4)

// 新建知识库弹窗
const createOpen = ref(false)
const createName = ref('')
const createDesc = ref('')
const createChunkSize = ref(500)
const createChunkOverlap = ref(80)
const createFormError = ref('')
const creating = ref(false)

// 重命名知识库弹窗
const renameTarget = ref<KBBase | null>(null)
const renameName = ref('')
const renameDesc = ref('')
const renameFormError = ref('')
const renaming = ref(false)

// 删除知识库确认弹窗
const deleteBaseTarget = ref<KBBase | null>(null)
const deletingBase = ref(false)

// 删除文档确认弹窗
const deleteDocTarget = ref<KBDocument | null>(null)
const deletingDoc = ref(false)

const kbEnvBusy = computed(() => envStore.installingKB || envStore.downloadingKBModel)
const kbAllReady = computed(() => envStore.kbReady && envStore.kbModelReady)
const kbModelDisplayName = computed(
  () => envStore.status?.kb_model_name || 'BAAI/bge-small-zh-v1.5',
)

const kbInstallLogs = computed<LogLine[]>(() => {
  if (!activeKBTaskId.value) return []
  return tasksStore.logsByTask[activeKBTaskId.value] ?? []
})

const unvectorizedCount = computed(() => {
  const base = kbStore.selectedBase
  if (!base) return 0
  return Math.max(0, base.chunk_count - base.vector_count)
})

const importStats = computed(() => {
  const summary = importSummary.value
  if (!summary) return null
  let ready = 0
  let partial = 0
  let failed = 0
  let chunks = 0
  for (const doc of summary.documents) {
    chunks += doc.chunk_count || 0
    if (doc.status === 'ready') ready++
    else if (doc.status === 'partial') partial++
    else if (doc.status === 'failed') failed++
  }
  return {
    total: summary.documents.length,
    ready,
    partial,
    failed,
    chunks,
    warnings: summary.warnings || [],
  }
})

const anyModalBusy = computed(
  () => creating.value || renaming.value || deletingBase.value || deletingDoc.value,
)

watch(
  () => kbStore.selectedBaseId,
  () => {
    importSummary.value = null
    backfillNote.value = null
  },
)

function bindKBTaskFromStarted(ev: TaskEventPayload): void {
  if (ev.kind !== 'env_install' || ev.type !== 'task:started' || !ev.task_id) return
  const payload = ev.payload as Partial<ActiveTask> | undefined
  const title = typeof payload?.title === 'string' ? payload.title : ''
  const isKBTask = title.includes('知识库')
  if (isKBTask || (awaitingKBTask.value && !title)) {
    activeKBTaskId.value = ev.task_id
    awaitingKBTask.value = false
    logsExpanded.value = true
  }
}

function bindKBTaskFromLog(ev: TaskLogEventPayload): void {
  if (ev.kind !== 'env_install' || !ev.task_id) return
  if (awaitingKBTask.value && !activeKBTaskId.value) {
    activeKBTaskId.value = ev.task_id
    awaitingKBTask.value = false
    logsExpanded.value = true
  }
}

function handleGlobalKeydown(ev: KeyboardEvent): void {
  if (ev.key !== 'Escape' || anyModalBusy.value) return
  if (deleteDocTarget.value) {
    deleteDocTarget.value = null
  } else if (deleteBaseTarget.value) {
    deleteBaseTarget.value = null
  } else if (renameTarget.value) {
    renameTarget.value = null
  } else if (createOpen.value) {
    createOpen.value = false
  }
}

onMounted(async () => {
  window.addEventListener('keydown', handleGlobalKeydown)

  unsubTaskEvent = onEvent<TaskEventPayload>(EVENTS.TASK_EVENT, bindKBTaskFromStarted)
  unsubTaskLog = onEvent<TaskLogEventPayload>(EVENTS.TASK_LOG, bindKBTaskFromLog)

  onFileDrop((_x, _y, paths) => {
    dragOver.value = false
    if (!paths || paths.length === 0) return
    void handleImportPaths(paths)
  }, true)

  const tasks: Array<Promise<unknown>> = [envStore.detect(), kbStore.loadBases()]
  if (!appStore.settings) {
    tasks.push(appStore.loadSettings())
  }
  await Promise.all(tasks)
})

onUnmounted(() => {
  window.removeEventListener('keydown', handleGlobalKeydown)
  offFileDrop()
  if (unsubTaskEvent) {
    unsubTaskEvent()
    unsubTaskEvent = null
  }
  if (unsubTaskLog) {
    unsubTaskLog()
    unsubTaskLog = null
  }
})

// ---------- 环境安装与向量模型下载 ----------

async function handleInstallKB(): Promise<void> {
  if (kbEnvBusy.value) return
  activeKBTaskId.value = ''
  awaitingKBTask.value = true
  logsExpanded.value = true
  const mirror = (appStore.settings?.pypi_mirror || '').trim()
  const ok = await envStore.installKB(mirror)
  awaitingKBTask.value = false
  if (ok) {
    workbench.notify('知识库组件 (kb-venv) 安装完成', 'ok')
  }
}

async function handleDownloadKBModel(): Promise<void> {
  if (kbEnvBusy.value) return
  if (!envStore.kbReady) {
    workbench.notify('请先点击「一键安装知识库组件」完成 kb-venv 安装', 'warn')
    return
  }
  activeKBTaskId.value = ''
  awaitingKBTask.value = true
  logsExpanded.value = true
  const ok = await envStore.downloadKBModel()
  awaitingKBTask.value = false
  if (ok) {
    workbench.notify(`语义向量模型 ${kbModelDisplayName.value} 下载完成`, 'ok')
  }
}

function handleClearKBLogs(): void {
  if (!activeKBTaskId.value) return
  tasksStore.clearTaskLogs(activeKBTaskId.value)
}

// ---------- 知识库 CRUD ----------

function openCreateModal(): void {
  createName.value = ''
  createDesc.value = ''
  createChunkSize.value = 500
  createChunkOverlap.value = 80
  createFormError.value = ''
  createOpen.value = true
}

async function submitCreateBase(): Promise<void> {
  const name = createName.value.trim()
  const chunkSize = Math.floor(Number(createChunkSize.value))
  const chunkOverlap = Math.floor(Number(createChunkOverlap.value))

  if (!name) {
    createFormError.value = '请填写知识库名称'
    return
  }
  if (!Number.isFinite(chunkSize) || chunkSize < 100 || chunkSize > 4000) {
    createFormError.value = '切片大小须在 100 至 4000 字符之间'
    return
  }
  if (!Number.isFinite(chunkOverlap) || chunkOverlap < 1 || chunkOverlap >= chunkSize) {
    createFormError.value = '切片重叠须为正整数且严格小于切片大小'
    return
  }

  createFormError.value = ''
  creating.value = true
  try {
    const created = await kbStore.createBase(name, createDesc.value.trim(), chunkSize, chunkOverlap)
    if (created) {
      createOpen.value = false
      searchQuery.value = ''
      workbench.notify(`已创建知识库「${created.name}」`, 'ok')
    }
  } finally {
    creating.value = false
  }
}

function openRenameModal(base: KBBase): void {
  renameTarget.value = base
  renameName.value = base.name
  renameDesc.value = base.description || ''
  renameFormError.value = ''
}

async function submitRenameBase(): Promise<void> {
  if (!renameTarget.value) return
  const name = renameName.value.trim()
  if (!name) {
    renameFormError.value = '知识库名称不能为空'
    return
  }
  renameFormError.value = ''
  renaming.value = true
  try {
    const updated = await kbStore.renameBase(renameTarget.value.id, name, renameDesc.value.trim())
    if (updated) {
      renameTarget.value = null
      workbench.notify(`已更新知识库「${updated.name}」`, 'ok')
    }
  } finally {
    renaming.value = false
  }
}

async function confirmDeleteBase(): Promise<void> {
  if (!deleteBaseTarget.value) return
  const targetName = deleteBaseTarget.value.name
  deletingBase.value = true
  try {
    const ok = await kbStore.deleteBase(deleteBaseTarget.value.id)
    if (ok) {
      deleteBaseTarget.value = null
      importSummary.value = null
      backfillNote.value = null
      searchQuery.value = ''
      kbStore.clearSearch()
      workbench.notify(`已删除知识库「${targetName}」`, 'ok')
    }
  } finally {
    deletingBase.value = false
  }
}

async function handleSelectBase(baseId: string): Promise<void> {
  if (kbStore.selectedBaseId === baseId) return
  searchQuery.value = ''
  importSummary.value = null
  backfillNote.value = null
  await kbStore.selectBase(baseId)
}

// ---------- 文档导入、删除与向量补建 ----------

async function pickAndImportFiles(): Promise<void> {
  if (!kbStore.selectedBase) {
    workbench.notify('请先选择或创建一个知识库', 'warn')
    return
  }
  if (kbStore.importing) {
    workbench.notify('正在导入文档，请等待当前批次完成', 'warn')
    return
  }
  try {
    const paths = await wailsApi.dialog.selectFiles('选择知识库文档', SUPPORTED_PATTERNS)
    if (!paths || paths.length === 0) return
    await handleImportPaths(paths)
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择文档失败', 'err')
  }
}

async function handleImportPaths(paths: string[]): Promise<void> {
  const base = kbStore.selectedBase
  if (!base) {
    workbench.notify('请先选择或创建一个知识库后再导入文档', 'warn')
    return
  }
  if (kbStore.importing) {
    workbench.notify('正在导入文档，请等待当前批次完成', 'warn')
    return
  }
  const cleanPaths = paths.map((p) => p.trim()).filter(Boolean)
  if (cleanPaths.length === 0) return

  backfillNote.value = null
  const res = await kbStore.importDocuments(base.id, cleanPaths)
  if (!res) return
  importSummary.value = res
  const okCount = res.documents.filter((d) => d.status === 'ready' || d.status === 'partial').length
  const failCount = res.documents.filter((d) => d.status === 'failed').length
  if (failCount === 0 && okCount > 0) {
    workbench.notify(`已导入 ${okCount} 篇文档`, 'ok')
  } else if (okCount > 0) {
    workbench.notify(`导入完成：成功 ${okCount} 篇，失败 ${failCount} 篇`, 'warn')
  } else {
    workbench.notify('本次未能成功导入任何文档，请查看下方提示详情', 'warn')
  }
}

function handleBrowserDrop(ev: DragEvent): void {
  dragOver.value = false
  if (isWailsRuntimeAvailable()) {
    return
  }
  const files = ev.dataTransfer?.files
  if (!files || files.length === 0) return
  const paths = Array.from(files)
    .map((f) => (f as File & { path?: string }).path || '')
    .filter(Boolean)
  if (paths.length > 0) {
    void handleImportPaths(paths)
  } else {
    workbench.notify('当前浏览环境未提供拖拽绝对路径，请点击「选择文档导入」', 'warn')
  }
}

async function confirmDeleteDoc(): Promise<void> {
  if (!deleteDocTarget.value) return
  const targetName = deleteDocTarget.value.file_name
  deletingDoc.value = true
  try {
    const ok = await kbStore.deleteDocument(deleteDocTarget.value.id)
    if (ok) {
      deleteDocTarget.value = null
      kbStore.clearSearch()
      workbench.notify(`已删除文档「${targetName}」`, 'ok')
    }
  } finally {
    deletingDoc.value = false
  }
}

async function handleBackfill(): Promise<void> {
  const base = kbStore.selectedBase
  if (!base || kbStore.backfilling) return
  if (!envStore.kbReady || !envStore.kbModelReady) {
    const missing = !envStore.kbReady
      ? `请先在顶部一键安装知识库组件 (kb-venv) 并下载 ${kbModelDisplayName.value} 模型`
      : `请先在顶部点击「下载语义向量模型」(${kbModelDisplayName.value})`
    workbench.notify(missing, 'warn')
    return
  }
  backfillNote.value = null
  const res = await kbStore.backfillEmbeddings(base.id)
  if (!res) return
  if (res.failed > 0 || res.warning) {
    backfillNote.value = {
      tone: 'warn',
      text: `补建完成：成功 ${res.updated} 个切片，失败 ${res.failed} 个切片${res.warning ? `（${res.warning}）` : ''}`,
    }
    workbench.notify(`补建向量部分完成：成功 ${res.updated}，失败 ${res.failed}`, 'warn')
  } else {
    backfillNote.value = {
      tone: 'ok',
      text: `已为 ${res.updated} 个切片补建向量索引，现已启用混合检索（BM25 + 向量 + RRF）。`,
    }
    workbench.notify(`已补建 ${res.updated} 个切片的向量索引`, 'ok')
  }
}

// ---------- 检索测试 ----------

async function handleSearch(): Promise<void> {
  const base = kbStore.selectedBase
  if (!base || kbStore.searching) return
  const q = searchQuery.value.trim()
  if (!q) {
    workbench.notify('请输入要测试的检索问题或关键词', 'warn')
    return
  }
  await kbStore.search(base.id, q, Number(searchTopK.value) || 4)
}

function handleSearchKeydown(ev: KeyboardEvent): void {
  if (ev.key === 'Enter' && !ev.isComposing) {
    ev.preventDefault()
    void handleSearch()
  }
}

// ---------- 展示辅助 ----------

function coverageText(base: KBBase): string {
  if (base.chunk_count === 0) return '待导入'
  if (base.vector_count === 0) return '仅关键词'
  return `向量 ${base.vector_count}/${base.chunk_count}`
}

function coverageTone(base: KBBase): string {
  if (base.chunk_count === 0 || base.vector_count === 0) return 'badge-neutral'
  if (base.vector_count >= base.chunk_count) return 'badge-ok'
  return 'badge-warn'
}

function docStatusText(status: string): string {
  switch (status) {
    case 'ready':
      return '已完成'
    case 'partial':
      return '仅关键词'
    case 'failed':
      return '失败'
    default:
      return status || '未知'
  }
}

function docStatusTone(status: string): string {
  switch (status) {
    case 'ready':
      return 'badge-ok'
    case 'partial':
      return 'badge-warn'
    case 'failed':
      return 'badge-err'
    default:
      return 'badge-neutral'
  }
}

function formatScore(score: number): string {
  if (!Number.isFinite(score)) return '0.0000'
  return score.toFixed(4)
}
</script>

<template>
  <div class="page-stack kb-page">
    <!-- 顶部环境就绪横幅 -->
    <section class="panel env-strip" :class="{ ready: kbAllReady }">
      <div class="env-strip-main">
        <div class="env-strip-info">
          <div class="env-strip-head">
            <CheckCircle2 v-if="kbAllReady" :size="15" class="env-icon ok" />
            <Cpu v-else :size="15" class="env-icon info" />
            <strong>
              {{ kbAllReady ? '知识库混合检索环境已就绪' : '增强能力（可选）：启用 PDF / DOCX 解析与语义向量检索' }}
            </strong>
            <span class="badge" :class="envStore.kbReady ? 'badge-ok' : 'badge-warn'">
              kb-venv {{ envStore.kbReady ? '已就绪' : '待安装' }}
            </span>
            <span class="badge" :class="envStore.kbModelReady ? 'badge-ok' : 'badge-neutral'">
              {{ kbModelDisplayName }} {{ envStore.kbModelReady ? '已下载' : '未下载' }}
            </span>
          </div>
          <p v-if="!kbAllReady" class="env-strip-desc">
            当前已可直接使用 TXT / MD / CSV / JSON / JSONL 导入与 BM25 关键词检索；安装轻量 CPU 组件
            （<code>kb-venv</code>：fastembed / pypdf / python-docx，不含 PyTorch）并下载
            <code>{{ kbModelDisplayName }}</code>（CPU ONNX，约 95 MB）后，即可启用 PDF / DOCX 解析与混合检索（BM25 + 语义向量 + RRF）。
          </p>
          <p v-else class="env-strip-desc ready-desc">
            已安装组件：{{ envStore.status?.kb_packages || 'fastembed, pypdf, python-docx' }} · CPU ONNX 本地推理，无需占用 PyTorch 显存。
          </p>
        </div>

        <div class="env-strip-actions">
          <button
            v-if="!envStore.kbReady"
            type="button"
            class="btn btn-sm btn-primary"
            :disabled="kbEnvBusy"
            @click="handleInstallKB"
          >
            <Loader2 v-if="envStore.installingKB" :size="12" class="spin" />
            <Download v-else :size="12" />
            <span>{{ envStore.installingKB ? '安装中…' : '一键安装知识库组件' }}</span>
          </button>

          <button
            v-if="!envStore.kbModelReady"
            type="button"
            class="btn btn-sm"
            :class="envStore.kbReady ? 'btn-primary' : 'btn-secondary'"
            :disabled="!envStore.kbReady || kbEnvBusy"
            :title="!envStore.kbReady ? '请先完成 kb-venv 组件安装后再下载语义向量模型' : '下载约 95 MB 的 CPU ONNX 向量模型'"
            @click="handleDownloadKBModel"
          >
            <Loader2 v-if="envStore.downloadingKBModel" :size="12" class="spin" />
            <Sparkles v-else :size="12" />
            <span>{{ envStore.downloadingKBModel ? '下载中…' : '下载语义向量模型' }}</span>
          </button>

          <button
            type="button"
            class="btn btn-sm btn-secondary"
            :disabled="envStore.detecting"
            @click="envStore.detect()"
          >
            <RefreshCw :size="12" :class="{ spin: envStore.detecting }" />
            <span>重新检测</span>
          </button>

          <button
            v-if="kbInstallLogs.length > 0 || kbEnvBusy || activeKBTaskId"
            type="button"
            class="btn btn-sm btn-ghost"
            @click="logsExpanded = !logsExpanded"
          >
            <ChevronUp v-if="logsExpanded" :size="13" />
            <ChevronDown v-else :size="13" />
            <span>{{ logsExpanded ? '收起日志' : '查看日志' }}</span>
          </button>
        </div>
      </div>

      <ErrorCard v-if="envStore.error" :error="envStore.error" class="env-error" @dismiss="envStore.clearError()" />

      <div v-if="logsExpanded" class="env-logs-wrap">
        <LogPanel
          :logs="kbInstallLogs"
          :title="activeKBTaskId ? `知识库环境任务日志（${activeKBTaskId}）` : '知识库环境任务日志'"
          empty-text="等待任务启动日志输出…"
          max-height="200px"
          show-clear
          @clear="handleClearKBLogs"
        />
      </div>
    </section>

    <ErrorCard :error="kbStore.error" @dismiss="kbStore.clearError()" />

    <!-- 主体双栏工作区 -->
    <div class="kb-layout">
      <!-- 左栏：知识库列表 -->
      <aside class="panel kb-sidebar-panel">
        <div class="panel-header">
          <div class="kb-list-title-wrap">
            <h3 class="section-title">知识库列表</h3>
            <span class="badge badge-neutral tabular-nums">{{ kbStore.bases.length }}</span>
          </div>
          <button type="button" class="btn btn-sm btn-primary" @click="openCreateModal">
            <Plus :size="12" />
            <span>新建</span>
          </button>
        </div>

        <div class="kb-list-body">
          <div v-if="kbStore.bases.length === 0" class="kb-list-empty">
            <p class="empty-state-title">暂无知识库</p>
            <p class="field-hint">点击上方「新建」创建首个本地知识库。</p>
          </div>

          <div
            v-for="base in kbStore.bases"
            :key="base.id"
            class="kb-item"
            :class="{ active: base.id === kbStore.selectedBaseId }"
            @click="handleSelectBase(base.id)"
          >
            <div class="kb-item-top">
              <span class="kb-item-name" :title="base.name">{{ base.name }}</span>
              <div class="kb-item-actions" @click.stop>
                <button
                  type="button"
                  class="btn btn-ghost btn-icon kb-mini-btn"
                  title="编辑名称与描述"
                  @click="openRenameModal(base)"
                >
                  <Pencil :size="12" />
                </button>
                <button
                  type="button"
                  class="btn btn-ghost btn-icon kb-mini-btn danger-icon"
                  title="删除知识库"
                  @click="deleteBaseTarget = base"
                >
                  <Trash2 :size="12" />
                </button>
              </div>
            </div>

            <div v-if="base.description" class="kb-item-desc" :title="base.description">
              {{ base.description }}
            </div>

            <div class="kb-item-meta">
              <span class="tabular-nums">{{ base.doc_count }} 文档 · {{ base.chunk_count }} 切片</span>
              <span class="badge" :class="coverageTone(base)">{{ coverageText(base) }}</span>
            </div>
          </div>
        </div>
      </aside>

      <!-- 右栏：当前知识库详情 -->
      <div class="kb-detail-col">
        <section v-if="!kbStore.selectedBase" class="panel kb-empty-detail">
          <div class="empty-state">
            <div class="empty-state-icon"><BookOpen :size="18" /></div>
            <h4 class="empty-state-title">请选择或新建知识库</h4>
            <p class="empty-state-desc">
              支持导入 TXT、MD、CSV、JSON、JSONL、PDF、DOCX，并可在此执行 BM25 关键词或混合向量检索测试。
            </p>
            <button type="button" class="btn btn-primary" @click="openCreateModal">
              <Plus :size="14" />
              <span>新建知识库</span>
            </button>
          </div>
        </section>

        <template v-else>
          <!-- 知识库概览与切片统计 -->
          <section class="panel">
            <div class="panel-header kb-detail-head">
              <div class="kb-detail-title-group">
                <div class="kb-detail-title-row">
                  <h3 class="section-title">{{ kbStore.selectedBase.name }}</h3>
                  <span class="badge badge-neutral tabular-nums">
                    切片 {{ kbStore.selectedBase.chunk_size }} / 重叠 {{ kbStore.selectedBase.chunk_overlap }}
                  </span>
                </div>
                <p v-if="kbStore.selectedBase.description" class="section-sub">
                  {{ kbStore.selectedBase.description }}
                </p>
              </div>

              <div class="page-toolbar-group">
                <button
                  v-if="unvectorizedCount > 0"
                  type="button"
                  class="btn btn-sm"
                  :class="kbAllReady ? 'btn-soft' : 'btn-secondary'"
                  :disabled="kbStore.backfilling"
                  :title="
                    kbAllReady
                      ? `为尚未向量化的 ${unvectorizedCount} 个切片补建语义向量索引`
                      : '请先在顶部安装 kb-venv 组件并下载语义向量模型后再补建向量'
                  "
                  @click="handleBackfill"
                >
                  <Loader2 v-if="kbStore.backfilling" :size="12" class="spin" />
                  <Sparkles v-else :size="12" />
                  <span class="tabular-nums">
                    {{ kbStore.backfilling ? '正在补建…' : `补建向量 (${unvectorizedCount})` }}
                  </span>
                </button>
                <button
                  type="button"
                  class="btn btn-sm btn-ghost"
                  title="重命名与修改描述"
                  @click="openRenameModal(kbStore.selectedBase)"
                >
                  <Pencil :size="13" />
                  <span>编辑</span>
                </button>
              </div>
            </div>

            <div class="panel-body detail-stats-body">
              <div class="kpi-strip">
                <div class="kpi-card">
                  <div class="kpi-label">文档数</div>
                  <div class="kpi-value">{{ kbStore.selectedBase.doc_count }}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">切片数</div>
                  <div class="kpi-value">{{ kbStore.selectedBase.chunk_count }}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">已向量化</div>
                  <div
                    class="kpi-value"
                    :class="
                      kbStore.selectedBase.chunk_count > 0 && unvectorizedCount === 0
                        ? 'ok-text'
                        : unvectorizedCount > 0
                          ? 'warn-text'
                          : ''
                    "
                  >
                    {{ kbStore.selectedBase.vector_count }}
                  </div>
                </div>
              </div>

              <div v-if="backfillNote" class="banner" :class="backfillNote.tone === 'ok' ? 'banner-ok' : 'banner-warn'">
                <CheckCircle2 v-if="backfillNote.tone === 'ok'" :size="14" class="banner-icon" />
                <AlertTriangle v-else :size="14" class="banner-icon" />
                <div class="banner-content">{{ backfillNote.text }}</div>
                <button type="button" class="btn btn-ghost btn-icon mini-close" @click="backfillNote = null">
                  <X :size="12" />
                </button>
              </div>
            </div>
          </section>

          <!-- 导入文档区 -->
          <section class="panel">
            <div class="panel-header">
              <div>
                <h3 class="section-title">导入文档</h3>
                <p class="section-sub">支持 TXT、MD、CSV、JSON、JSONL、PDF、DOCX 多文件导入与自动切片</p>
              </div>
              <button
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="kbStore.importing"
                @click="pickAndImportFiles"
              >
                <Loader2 v-if="kbStore.importing" :size="12" class="spin" />
                <FileUp v-else :size="12" />
                <span>{{ kbStore.importing ? '正在导入…' : '选择文档导入' }}</span>
              </button>
            </div>

            <div class="panel-body form-stack">
              <div
                class="drop-zone"
                :class="{ active: dragOver, busy: kbStore.importing }"
                @dragover.prevent="dragOver = true"
                @dragleave.prevent="dragOver = false"
                @drop.prevent="handleBrowserDrop"
              >
                <Upload :size="18" class="drop-icon" />
                <div class="drop-text">
                  <strong>拖入文档到此处自动导入，或点击右上角「选择文档导入」</strong>
                  <span>若语义向量环境尚未就绪，系统会自动仅建立 BM25 关键词索引，后续可随时一键「补建向量」</span>
                </div>
              </div>

              <div v-if="kbStore.importing" class="banner banner-info">
                <Loader2 :size="14" class="spin banner-icon" />
                <div class="banner-content">正在解析文档、执行切片并构建索引，请稍候…</div>
              </div>

              <div
                v-if="importStats"
                class="import-summary"
                :class="importStats.failed > 0 || importStats.warnings.length > 0 ? 'warn' : 'ok'"
              >
                <div class="import-summary-head">
                  <div class="import-summary-title">
                    <CheckCircle2 v-if="importStats.failed === 0" :size="14" />
                    <AlertTriangle v-else :size="14" />
                    <span class="tabular-nums">
                      本次导入共处理 {{ importStats.total }} 篇：已完成 {{ importStats.ready }} 篇 · 仅关键词
                      {{ importStats.partial }} 篇 · 失败 {{ importStats.failed }} 篇（新增 {{ importStats.chunks }} 个切片）
                    </span>
                  </div>
                  <button
                    type="button"
                    class="btn btn-ghost btn-icon mini-close"
                    title="关闭摘要"
                    @click="importSummary = null"
                  >
                    <X :size="12" />
                  </button>
                </div>

                <ul v-if="importStats.warnings.length > 0" class="summary-warn-list">
                  <li v-for="(warn, wIdx) in importStats.warnings" :key="wIdx">{{ warn }}</li>
                </ul>

                <div v-if="importSummary && importSummary.documents.length > 0" class="summary-file-list">
                  <div
                    v-for="doc in importSummary.documents"
                    :key="doc.id"
                    class="summary-file-row"
                  >
                    <span class="summary-file-name">{{ doc.file_name }}</span>
                    <span class="badge" :class="docStatusTone(doc.status)">{{ docStatusText(doc.status) }}</span>
                    <span class="field-hint tabular-nums">{{ doc.chunk_count }} 切片</span>
                    <span v-if="doc.error_summary" class="summary-file-err">{{ doc.error_summary }}</span>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <!-- 文档列表 -->
          <section class="panel">
            <div class="panel-header">
              <div>
                <h3 class="section-title">文档列表</h3>
                <p class="section-sub">管理当前知识库内的文档切片与向量状态</p>
              </div>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="kbStore.loading"
                @click="kbStore.loadDocuments(kbStore.selectedBase.id)"
              >
                <RefreshCw :size="12" :class="{ spin: kbStore.loading }" />
                <span>刷新</span>
              </button>
            </div>

            <div v-if="kbStore.documents.length === 0" class="empty-state doc-empty">
              <p class="empty-state-title">当前知识库还没有文档</p>
              <p class="empty-state-desc">使用上方导入区选择或拖入文档，系统将自动完成解析与切片。</p>
            </div>

            <div v-else class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>文件名</th>
                    <th>格式 / 大小</th>
                    <th>切片 / 向量</th>
                    <th>状态</th>
                    <th>导入时间</th>
                    <th class="col-actions">操作</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="doc in kbStore.documents" :key="doc.id">
                    <td>
                      <div class="doc-name" :title="doc.source_path">{{ doc.file_name }}</div>
                      <div v-if="doc.error_summary" class="doc-err-text" :title="doc.error_summary">
                        {{ doc.error_summary }}
                      </div>
                    </td>
                    <td class="cell-nowrap">
                      <span class="badge badge-neutral">{{ (doc.file_type || 'txt').toUpperCase() }}</span>
                      <span class="field-hint tabular-nums doc-size">{{ formatBytes(doc.size_bytes) }}</span>
                    </td>
                    <td class="cell-nowrap tabular-nums">
                      <span>{{ doc.chunk_count }} 片</span>
                      <span class="field-hint">
                        · {{ doc.chunk_count === 0 ? '—' : doc.indexed_with_vec ? '已向量化' : '无向量' }}
                      </span>
                    </td>
                    <td class="cell-nowrap">
                      <span class="badge" :class="docStatusTone(doc.status)">
                        {{ docStatusText(doc.status) }}
                      </span>
                    </td>
                    <td class="cell-nowrap tabular-nums field-hint">
                      {{ formatTime(doc.created_at) }}
                    </td>
                    <td class="cell-nowrap">
                      <div class="doc-actions">
                        <button
                          type="button"
                          class="btn btn-sm btn-ghost danger-icon"
                          title="删除文档"
                          @click="deleteDocTarget = doc"
                        >
                          <Trash2 :size="13" />
                          <span>删除</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <!-- 检索测试面板 -->
          <section class="panel">
            <div class="panel-header">
              <div>
                <h3 class="section-title">检索测试</h3>
                <p class="section-sub">实时验证当前知识库的召回效果、相似度得分与降级提示</p>
              </div>
              <span
                v-if="kbStore.searchResult"
                class="badge"
                :class="kbStore.searchResult.mode === 'hybrid' ? 'badge-ok' : 'badge-neutral'"
              >
                {{ kbStore.searchResult.mode === 'hybrid' ? '混合检索 (BM25 + 向量)' : '关键词检索 (BM25)' }}
              </span>
            </div>

            <div class="panel-body form-stack">
              <div class="search-bar">
                <input
                  v-model="searchQuery"
                  type="text"
                  class="input search-input"
                  placeholder="输入测试问题或关键词，按 Enter 发起检索测试"
                  @keydown="handleSearchKeydown"
                />
                <label class="topk-label">
                  <span>Top-K</span>
                  <select v-model.number="searchTopK" class="select topk-select tabular-nums">
                    <option :value="2">2</option>
                    <option :value="4">4</option>
                    <option :value="6">6</option>
                    <option :value="8">8</option>
                  </select>
                </label>
                <button
                  type="button"
                  class="btn btn-primary"
                  :disabled="!searchQuery.trim() || kbStore.searching || kbStore.selectedBase.chunk_count === 0"
                  @click="handleSearch"
                >
                  <Loader2 v-if="kbStore.searching" :size="13" class="spin" />
                  <Search v-else :size="13" />
                  <span>{{ kbStore.searching ? '检索中…' : '检索测试' }}</span>
                </button>
              </div>

              <template v-if="kbStore.searchResult">
                <div v-if="kbStore.searchResult.warning" class="banner banner-warn">
                  <AlertTriangle :size="14" class="banner-icon" />
                  <div class="banner-content">{{ kbStore.searchResult.warning }}</div>
                </div>

                <div v-if="kbStore.searchResult.citations.length === 0" class="search-empty">
                  未检索到匹配片段，可尝试更换关键词或确认已导入相关文档。
                </div>

                <div v-else class="hit-list">
                  <div
                    v-for="(hit, idx) in kbStore.searchResult.citations"
                    :key="`${hit.chunk_id}-${idx}`"
                    class="hit-card"
                  >
                    <div class="hit-head">
                      <span class="hit-rank tabular-nums">#{{ idx + 1 }}</span>
                      <span class="hit-doc">{{ hit.doc_name }}</span>
                      <span class="badge badge-neutral tabular-nums">#{{ hit.chunk_index }}</span>
                      <span class="badge" :class="hit.mode === 'hybrid' ? 'badge-ok' : 'badge-neutral'">
                        {{ hit.mode === 'hybrid' ? '混合' : '关键词' }}
                      </span>
                      <span class="hit-score tabular-nums">得分 {{ formatScore(hit.score) }}</span>
                    </div>
                    <div class="hit-content">{{ hit.content }}</div>
                  </div>
                </div>
              </template>
            </div>
          </section>
        </template>
      </div>
    </div>

    <!-- 新建知识库弹窗 -->
    <div v-if="createOpen" class="modal-backdrop" @click.self="!creating && (createOpen = false)">
      <div class="modal-dialog" role="dialog" aria-modal="true" aria-label="新建知识库">
        <div class="modal-header">
          <h3 class="modal-title">新建知识库</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="creating"
            @click="createOpen = false"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">名称</label>
            <input
              v-model="createName"
              type="text"
              class="input"
              placeholder="例如 产品手册 / 内部 FAQ"
              @keyup.enter="submitCreateBase"
            />
          </div>
          <div class="form-field">
            <label class="field-label">描述（可选）</label>
            <textarea
              v-model="createDesc"
              class="textarea"
              rows="2"
              placeholder="简要说明该知识库的适用主题或资料来源"
            />
          </div>
          <div class="form-grid-2">
            <div class="form-field">
              <label class="field-label">切片大小 (chunk_size)</label>
              <input
                v-model.number="createChunkSize"
                type="number"
                min="100"
                max="4000"
                step="50"
                class="input tabular-nums"
              />
            </div>
            <div class="form-field">
              <label class="field-label">切片重叠 (chunk_overlap)</label>
              <input
                v-model.number="createChunkOverlap"
                type="number"
                min="1"
                max="2000"
                step="10"
                class="input tabular-nums"
              />
            </div>
          </div>
          <span class="field-hint">
            按字符数递归切分，默认切片 500 / 重叠 80；重叠长度须大于 0 且小于切片大小。
          </span>
          <div v-if="createFormError" class="banner banner-err">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">{{ createFormError }}</div>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" :disabled="creating" @click="createOpen = false">
            取消
          </button>
          <button type="button" class="btn btn-primary" :disabled="creating" @click="submitCreateBase">
            <Loader2 v-if="creating" :size="13" class="spin" />
            <span>{{ creating ? '创建中…' : '创建知识库' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 重命名知识库弹窗 -->
    <div v-if="renameTarget" class="modal-backdrop" @click.self="!renaming && (renameTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true" aria-label="编辑知识库">
        <div class="modal-header">
          <h3 class="modal-title">编辑知识库</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="renaming"
            @click="renameTarget = null"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">名称</label>
            <input
              v-model="renameName"
              type="text"
              class="input"
              @keyup.enter="submitRenameBase"
            />
          </div>
          <div class="form-field">
            <label class="field-label">描述（可选）</label>
            <textarea v-model="renameDesc" class="textarea" rows="2" />
          </div>
          <div v-if="renameFormError" class="banner banner-err">
            <AlertTriangle :size="14" class="banner-icon" />
            <div class="banner-content">{{ renameFormError }}</div>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" :disabled="renaming" @click="renameTarget = null">
            取消
          </button>
          <button type="button" class="btn btn-primary" :disabled="renaming" @click="submitRenameBase">
            <Loader2 v-if="renaming" :size="13" class="spin" />
            <span>{{ renaming ? '保存中…' : '保存修改' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 删除知识库确认弹窗 -->
    <div
      v-if="deleteBaseTarget"
      class="modal-backdrop"
      @click.self="!deletingBase && (deleteBaseTarget = null)"
    >
      <div class="modal-dialog" role="dialog" aria-modal="true" aria-label="删除知识库确认">
        <div class="modal-header">
          <h3 class="modal-title">删除知识库</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="deletingBase"
            @click="deleteBaseTarget = null"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            确定删除知识库 <strong>{{ deleteBaseTarget.name }}</strong> 吗？其下全部
            <strong class="tabular-nums">{{ deleteBaseTarget.doc_count }}</strong> 篇文档与
            <strong class="tabular-nums">{{ deleteBaseTarget.chunk_count }}</strong>
            个切片将被级联删除且无法恢复。
          </p>
        </div>
        <div class="modal-footer">
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="deletingBase"
            @click="deleteBaseTarget = null"
          >
            取消
          </button>
          <button
            type="button"
            class="btn btn-danger-solid"
            :disabled="deletingBase"
            @click="confirmDeleteBase"
          >
            <Loader2 v-if="deletingBase" :size="13" class="spin" />
            <span>{{ deletingBase ? '删除中…' : '确认删除' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 删除文档确认弹窗 -->
    <div
      v-if="deleteDocTarget"
      class="modal-backdrop"
      @click.self="!deletingDoc && (deleteDocTarget = null)"
    >
      <div class="modal-dialog" role="dialog" aria-modal="true" aria-label="删除文档确认">
        <div class="modal-header">
          <h3 class="modal-title">删除文档</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="deletingDoc"
            @click="deleteDocTarget = null"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            确定删除文档 <strong>{{ deleteDocTarget.file_name }}</strong> 吗？其关联的切片与向量记录将一并删除且无法恢复。
          </p>
        </div>
        <div class="modal-footer">
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="deletingDoc"
            @click="deleteDocTarget = null"
          >
            取消
          </button>
          <button
            type="button"
            class="btn btn-danger-solid"
            :disabled="deletingDoc"
            @click="confirmDeleteDoc"
          >
            <Loader2 v-if="deletingDoc" :size="13" class="spin" />
            <span>{{ deletingDoc ? '删除中…' : '确认删除' }}</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.env-strip {
  padding: 12px 14px;
  background: var(--bg-topbar);
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.env-strip.ready {
  background: #f6fbf8;
  border-color: #c9e8d6;
}

.env-strip-main {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.env-strip-info {
  flex: 1;
  min-width: 260px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.env-strip-head {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 13px;
  color: var(--text-primary);
}

.env-icon.ok {
  color: var(--status-ok);
  flex-shrink: 0;
}

.env-icon.info {
  color: var(--accent);
  flex-shrink: 0;
}

.env-strip-desc {
  margin: 0;
  font-size: 12px;
  line-height: 1.5;
  color: var(--text-secondary);
}

.env-strip-desc.ready-desc {
  color: var(--status-ok);
}

.env-strip-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  flex-shrink: 0;
}

.env-error {
  margin-top: 2px;
}

.env-logs-wrap {
  padding-top: 2px;
}

.kb-layout {
  display: grid;
  grid-template-columns: 270px minmax(0, 1fr);
  gap: 14px;
  align-items: start;
}

.kb-sidebar-panel {
  display: flex;
  flex-direction: column;
  max-height: calc(100vh - 180px);
}

.kb-list-title-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.kb-list-body {
  padding: 8px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.kb-list-empty {
  padding: 24px 12px;
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.kb-item {
  padding: 10px 10px;
  border-radius: var(--radius-control);
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 5px;
  transition: background-color 0.12s ease, border-color 0.12s ease;
}

.kb-item:hover:not(.active) {
  background: var(--bg-surface);
  border-color: var(--border-default);
}

.kb-item.active {
  background: var(--accent-soft);
  border-color: #c5dbf8;
}

.kb-item-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.kb-item-name {
  flex: 1;
  min-width: 0;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kb-item.active .kb-item-name {
  color: var(--accent-text);
}

.kb-item-actions {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  opacity: 0.72;
  flex-shrink: 0;
}

.kb-item:hover .kb-item-actions {
  opacity: 1;
}

.kb-mini-btn {
  width: 22px;
  height: 22px;
}

.kb-item-desc {
  font-size: 11.5px;
  color: var(--text-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kb-item-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
  color: var(--text-secondary);
}

.kb-detail-col {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.kb-empty-detail {
  min-height: 280px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.kb-detail-head {
  align-items: flex-start;
  flex-wrap: wrap;
}

.kb-detail-title-group {
  min-width: 0;
  flex: 1;
}

.kb-detail-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.detail-stats-body {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.ok-text {
  color: var(--status-ok);
}

.warn-text {
  color: var(--status-warn);
}

.drop-zone {
  --wails-drop-target: drop;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 6px;
  padding: 18px 16px;
  border-radius: var(--radius-panel);
  border: 1px dashed #c4cddb;
  background: var(--bg-surface);
  transition: border-color 0.14s ease, background-color 0.14s ease;
}

.drop-zone.active {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.drop-zone.busy {
  opacity: 0.72;
}

.drop-icon {
  color: var(--accent);
}

.drop-text {
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 12.5px;
  color: var(--text-secondary);
}

.drop-text strong {
  color: var(--text-primary);
}

.import-summary {
  padding: 10px 12px;
  border-radius: var(--radius-control);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.import-summary.ok {
  background: var(--status-ok-bg);
  border-color: #bce5cf;
  color: var(--status-ok);
}

.import-summary.warn {
  background: var(--status-warn-bg);
  border-color: #f4d88c;
  color: var(--status-warn);
}

.import-summary-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.import-summary-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 600;
}

.mini-close {
  width: 20px;
  height: 20px;
  flex-shrink: 0;
}

.summary-warn-list {
  margin: 0;
  padding-left: 18px;
  font-size: 12px;
  line-height: 1.5;
  color: var(--text-primary);
}

.summary-file-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.summary-file-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 12px;
  color: var(--text-primary);
  padding: 4px 8px;
  border-radius: 5px;
  background: rgba(255, 255, 255, 0.72);
}

.summary-file-name {
  font-weight: 500;
}

.summary-file-err {
  color: var(--status-err);
  font-size: 11.5px;
  word-break: break-word;
}

.doc-empty {
  padding: 26px 16px;
}

.doc-name {
  font-weight: 500;
  color: var(--text-primary);
  word-break: break-all;
}

.doc-err-text {
  margin-top: 2px;
  font-size: 11.5px;
  color: var(--status-warn);
  word-break: break-word;
}

.doc-size {
  margin-left: 6px;
}

.cell-nowrap {
  white-space: nowrap;
}

.col-actions {
  width: 84px;
}

.doc-actions {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  flex-wrap: nowrap;
  white-space: nowrap;
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.search-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.search-input {
  flex: 1;
  min-width: 200px;
}

.topk-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  white-space: nowrap;
}

.topk-select {
  width: 68px;
}

.search-empty {
  padding: 20px 12px;
  text-align: center;
  font-size: 12.5px;
  color: var(--text-secondary);
  background: var(--bg-surface);
  border: 1px dashed var(--border-default);
  border-radius: var(--radius-control);
}

.hit-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.hit-card {
  padding: 10px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.hit-head {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
  font-size: 12px;
}

.hit-rank {
  font-weight: 600;
  color: var(--accent-text);
}

.hit-doc {
  font-weight: 600;
  color: var(--text-primary);
}

.hit-score {
  margin-left: auto;
  font-size: 11.5px;
  color: var(--text-secondary);
}

.hit-content {
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--text-primary);
  white-space: pre-wrap;
  word-break: break-word;
}

.confirm-text {
  margin: 0;
  font-size: 13px;
  line-height: 1.6;
}

@media (max-width: 960px) {
  .kb-layout {
    grid-template-columns: 1fr;
  }

  .kb-sidebar-panel {
    max-height: 260px;
  }
}
</style>
