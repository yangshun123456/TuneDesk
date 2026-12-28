<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  AlertCircle,
  Boxes,
  Download,
  FolderOpen,
  FolderPlus,
  HardDrive,
  Heart,
  Loader2,
  Lock,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  X,
  FileDown,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import {
  assessHFModelCompatibility,
  basenamePath,
  estimateHFModelFit,
  formatBytes,
  formatCount,
  formatModelCategory,
  formatModelSource,
  formatParamsCount,
  formatQuantLabel,
} from '@/lib/format'
import { parseTaskConflict, wailsApi, type ModelRecord, type PresetModel } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useTasksStore } from '@/stores/tasks'
import { useTrainStore } from '@/stores/train'

type ModelsTab = 'local' | 'search' | 'queue' | 'convert'

const appStore = useAppStore()
const envStore = useEnvStore()
const modelsStore = useModelsStore()
const tasksStore = useTasksStore()
const trainStore = useTrainStore()
const workbench = useWorkbench()

const activeTab = ref<ModelsTab>('local')

// 搜索与下载
const skippedCleanupOpen = ref(false)

async function confirmCleanSkippedCaches(): Promise<void> {
  skippedCleanupOpen.value = false
  const res = await envStore.cleanCache(['hf_incomplete'])
  if (!res) {
    workbench.notify(envStore.error?.userMessage || '清理残缺缓存失败', 'err')
    return
  }
  await modelsStore.scanAndList()
  if (res.warnings && res.warnings.length > 0) {
    workbench.notify(`已清理 ${res.removed_count} 项，释放 ${formatBytes(res.freed_bytes)}（提示：${res.warnings[0]}）`, 'warn')
  } else {
    workbench.notify(`已清理 ${res.removed_count} 项残缺缓存，释放 ${formatBytes(res.freed_bytes)}`, 'ok')
  }
}

const presetCapabilityFilter = ref<'all' | 'llm' | 'asr' | 'tts'>('all')
const filteredPresets = computed(() => {
  if (presetCapabilityFilter.value === 'all') return modelsStore.presets
  return modelsStore.presets.filter(
    (p) => (p.capability || 'llm') === presetCapabilityFilter.value,
  )
})
const USABLE_CATEGORIES = new Set([
  'all',
  'text-generation',
  'image-text-to-text',
  'automatic-speech-recognition',
  'text-to-speech',
])
const searchQuery = ref('')
const searchCategory = ref('text-generation')
const onlyUsable = ref(true)
const searchParamRange = ref<'all' | 'le1b' | '1b_4b' | '4b_9b' | '9b_20b' | 'gt20b'>('all')
const searchSizeRange = ref<'all' | 'lt2g' | '2_6g' | '6_12g' | 'gt12g'>('all')
const pageSize = ref(20)
const downloadList = computed(() => Object.values(modelsStore.downloads).reverse())
const downloadedRepoSet = computed(() => new Set(modelsStore.localModels.map((m) => m.repo_id)))

const GIB = 1024 * 1024 * 1024

const PARAM_RANGE_BOUNDS: Record<
  'all' | 'le1b' | '1b_4b' | '4b_9b' | '9b_20b' | 'gt20b',
  { min: number; max: number; label: string }
> = {
  all: { min: 0, max: 0, label: '全部参数量' },
  le1b: { min: 0, max: 1_000_000_000, label: '≤ 1B' },
  '1b_4b': { min: 1_000_000_001, max: 4_000_000_000, label: '1B ~ 4B' },
  '4b_9b': { min: 4_000_000_001, max: 9_000_000_000, label: '4B ~ 9B' },
  '9b_20b': { min: 9_000_000_001, max: 20_000_000_000, label: '9B ~ 20B' },
  gt20b: { min: 20_000_000_001, max: 0, label: '> 20B' },
}

const SIZE_RANGE_BOUNDS: Record<
  'all' | 'lt2g' | '2_6g' | '6_12g' | 'gt12g',
  { min: number; max: number; label: string }
> = {
  all: { min: 0, max: 0, label: '全部体积' },
  lt2g: { min: 0, max: 2 * GIB, label: '< 2 GB' },
  '2_6g': { min: 2 * GIB + 1, max: 6 * GIB, label: '2 ~ 6 GB' },
  '6_12g': { min: 6 * GIB + 1, max: 12 * GIB, label: '6 ~ 12 GB' },
  gt12g: { min: 12 * GIB + 1, max: 0, label: '> 12 GB' },
}

watch(
  () => envStore.isTorch,
  (isTorch) => {
    if (isTorch && activeTab.value === 'convert') {
      activeTab.value = 'local'
    }
  },
  { immediate: true },
)

watch(
  () => activeTab.value,
  (tab) => {
    if (tab === 'search' && !modelsStore.searchHasLoaded && !modelsStore.searching) {
      void runSearch(searchQuery.value, 1)
    }
  },
)

// 导入本地目录弹窗
const importOpen = ref(false)
const importDir = ref('')
const importAlias = ref('')
const importing = ref(false)

// 删除确认弹窗
const deleteTarget = ref<ModelRecord | null>(null)
const deleteFiles = ref(false)
const deleting = ref(false)
const linkedAdapterCount = computed(() => {
  if (!deleteTarget.value) return 0
  return trainStore.adapters.filter((a) => a.base_model_id === deleteTarget.value?.id).length
})

// HF 转 MLX
const convertForm = ref({
  source_path: '',
  output_dir: '',
  repo_id: '',
  quantize: true,
  q_bits: 4,
})
const convertTaskId = ref('')
const converting = ref(false)
const convertLogs = computed(() => {
  if (convertTaskId.value) {
    return tasksStore.logsByTask[convertTaskId.value] ?? []
  }
  if (tasksStore.activeTask?.kind === 'convert_mlx') {
    return tasksStore.logsByTask[tasksStore.activeTask.id] ?? []
  }
  return []
})
const isConverting = computed(
  () => converting.value || tasksStore.activeTask?.kind === 'convert_mlx',
)

const totalMemGB = computed(() => {
  if (envStore.isTorch && envStore.vramGB > 0) return envStore.vramGB
  return envStore.status?.total_mem_gb || appStore.totalMemGB || 0
})

function presetFitBadge(preset: PresetModel): { label: string; cls: string } {
  const memUnit = envStore.isTorch && envStore.vramGB > 0 ? '显存' : '内存'
  if (totalMemGB.value <= 0) return { label: `建议 ${preset.min_mem_gb} GB+`, cls: 'badge-neutral' }
  if (totalMemGB.value >= preset.min_mem_gb * 1.25) return { label: `${memUnit}充足`, cls: 'badge-ok' }
  if (totalMemGB.value >= preset.min_mem_gb) return { label: '推荐尝试', cls: 'badge-accent' }
  return { label: `建议 ${preset.min_mem_gb} GB+`, cls: 'badge-warn' }
}

onMounted(async () => {
  await Promise.all([modelsStore.scanAndList(), modelsStore.loadPresets(), trainStore.loadAdapters()])
})

async function handleScan(): Promise<void> {
  await modelsStore.scanAndList()
  if (modelsStore.skippedModels.length > 0) {
    workbench.notify(`已完成扫描，跳过 ${modelsStore.skippedModels.length} 个未识别或未完成目录`, 'warn')
    return
  }
  workbench.notify('已完成本地模型库扫描', 'ok')
}

function isDownloadUnrecognized(item: { status: string; message: string }): boolean {
  return (
    item.status === 'completed' &&
    (item.message.includes('未加入本地模型库') || item.message.includes('自动扫描模型库失败'))
  )
}

async function runSearch(query: string, page: number): Promise<void> {
  if (onlyUsable.value && !USABLE_CATEGORIES.has(searchCategory.value)) {
    searchCategory.value = 'text-generation'
  }
  const paramBounds = PARAM_RANGE_BOUNDS[searchParamRange.value]
  const sizeBounds = SIZE_RANGE_BOUNDS[searchSizeRange.value]
  await modelsStore.searchHFPageFiltered(
    query.trim(),
    searchCategory.value,
    paramBounds.min,
    paramBounds.max,
    page,
    pageSize.value,
    sizeBounds.min,
    sizeBounds.max,
    onlyUsable.value,
  )
}

async function handleSearch(): Promise<void> {
  await runSearch(searchQuery.value, 1)
}

async function handleFilterChange(): Promise<void> {
  await runSearch(searchQuery.value, 1)
}

async function handleClearSearch(): Promise<void> {
  searchQuery.value = ''
  await runSearch('', 1)
}

async function handleResetAllFilters(): Promise<void> {
  searchQuery.value = ''
  searchCategory.value = 'text-generation'
  onlyUsable.value = true
  searchParamRange.value = 'all'
  searchSizeRange.value = 'all'
  await runSearch('', 1)
}

async function handleSearchPage(nextPage: number): Promise<void> {
  if (nextPage < 1 || modelsStore.searching) return
  await modelsStore.searchHFPageFiltered(
    modelsStore.lastSearchQuery,
    modelsStore.lastSearchCategory || searchCategory.value,
    modelsStore.lastMinParams,
    modelsStore.lastMaxParams,
    nextPage,
    pageSize.value,
    modelsStore.lastMinBytes,
    modelsStore.lastMaxBytes,
    modelsStore.lastOnlyUsable,
  )
}

async function handlePageSizeChange(): Promise<void> {
  await modelsStore.searchHFPageFiltered(
    modelsStore.lastSearchQuery,
    modelsStore.lastSearchCategory || searchCategory.value,
    modelsStore.lastMinParams,
    modelsStore.lastMaxParams,
    1,
    pageSize.value,
    modelsStore.lastMinBytes,
    modelsStore.lastMaxBytes,
    modelsStore.lastOnlyUsable,
  )
}

async function handleDownload(repoId: string): Promise<void> {
  const tid = await modelsStore.startDownload(repoId)
  if (tid) {
    activeTab.value = 'queue'
    workbench.notify(`已加入下载队列：${repoId}`, 'info')
  }
}

async function handleCancelDownload(taskId: string): Promise<void> {
  const ok = await modelsStore.cancelDownload(taskId)
  if (ok) workbench.notify('已取消下载任务', 'info')
}

async function handleReveal(path: string): Promise<void> {
  try {
    await wailsApi.revealInFinder(path)
  } catch (err) {
    workbench.notify(
      err instanceof Error
        ? err.message
        : envStore.isTorch
          ? '无法在资源管理器中打开路径'
          : '无法在访达中打开路径',
      'err',
    )
  }
}

function openImportModal(): void {
  importDir.value = ''
  importAlias.value = ''
  importOpen.value = true
}

async function pickImportDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory(
      envStore.isTorch ? '选择本地模型目录' : '选择本地 MLX 模型目录',
    )
    if (dir) {
      importDir.value = dir
      if (!importAlias.value) {
        const seg = basenamePath(dir)
        importAlias.value = seg ? `local/${seg}` : ''
      }
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function submitImport(): Promise<void> {
  if (!importDir.value.trim()) return
  importing.value = true
  try {
    const rec = await modelsStore.importLocal(importDir.value.trim(), importAlias.value.trim())
    if (rec) {
      importOpen.value = false
      workbench.notify(`已导入模型：${rec.repo_id}`, 'ok')
    }
  } finally {
    importing.value = false
  }
}

function openDeleteModal(model: ModelRecord): void {
  deleteTarget.value = model
  deleteFiles.value = model.source === 'converted' || model.source === 'fused'
}

async function confirmDelete(): Promise<void> {
  if (!deleteTarget.value) return
  deleting.value = true
  try {
    const affected = await modelsStore.deleteModel(deleteTarget.value.id, deleteFiles.value)
    if (affected !== null) {
      workbench.notify(
        affected > 0 ? `已移除模型记录（关联 ${affected} 个 Adapter 已解绑）` : '已移除模型记录',
        'ok',
      )
      deleteTarget.value = null
    }
  } finally {
    deleting.value = false
  }
}

async function pickConvertSource(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择 Hugging Face 原始模型目录')
    if (dir) {
      convertForm.value.source_path = dir
      if (!convertForm.value.repo_id) {
        const name = basenamePath(dir) || 'model'
        convertForm.value.repo_id = `converted/${name}${convertForm.value.quantize ? `-${convertForm.value.q_bits}bit` : ''}`
      }
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择源目录失败', 'err')
  }
}

async function pickConvertOutput(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择转换输出目录')
    if (dir) {
      convertForm.value.output_dir = dir
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择输出目录失败', 'err')
  }
}

async function submitConvert(): Promise<void> {
  if (!convertForm.value.source_path.trim()) {
    workbench.notify('请先选择待转换的 Hugging Face 模型目录', 'warn')
    return
  }
  converting.value = true
  try {
    const tid = await modelsStore.startConvert({
      source_path: convertForm.value.source_path.trim(),
      output_dir: convertForm.value.output_dir.trim(),
      repo_id: convertForm.value.repo_id.trim(),
      quantize: convertForm.value.quantize,
      q_bits: convertForm.value.quantize ? Number(convertForm.value.q_bits) : 0,
    })
    if (tid) {
      convertTaskId.value = tid
      workbench.notify('已开始 HF 转 MLX 任务', 'info')
      return
    }
    const conflict = parseTaskConflict(modelsStore.error)
    if (conflict) {
      modelsStore.clearError()
      workbench.resolveConflict(conflict, () => submitConvert())
    }
  } finally {
    converting.value = false
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="modelsStore.error" @dismiss="modelsStore.clearError()" />

    <div class="page-toolbar">
      <div class="segmented" role="tablist">
        <button
          type="button"
          class="segmented-item"
          :class="{ active: activeTab === 'local' }"
          @click="activeTab = 'local'"
        >
          <Boxes :size="13" />
          <span>本地模型库</span>
          <span class="badge badge-neutral tabular-nums">{{ modelsStore.localModels.length }}</span>
        </button>
        <button
          type="button"
          class="segmented-item"
          :class="{ active: activeTab === 'search' }"
          @click="activeTab = 'search'"
        >
          <Sparkles :size="13" />
          <span>推荐与搜索</span>
        </button>
        <button
          type="button"
          class="segmented-item"
          :class="{ active: activeTab === 'queue' }"
          @click="activeTab = 'queue'"
        >
          <Download :size="13" />
          <span>下载队列</span>
          <span
            v-if="modelsStore.activeDownloads.length"
            class="badge badge-accent tabular-nums"
          >
            {{ modelsStore.activeDownloads.length }}
          </span>
        </button>
        <button
          v-if="!envStore.isTorch"
          type="button"
          class="segmented-item"
          :class="{ active: activeTab === 'convert' }"
          @click="activeTab = 'convert'"
        >
          <RefreshCw :size="13" />
          <span>HF 转 MLX</span>
        </button>
      </div>

      <div class="page-toolbar-group">
        <span v-if="appStore.freeDiskGB > 0" class="disk-pill tabular-nums">
          <HardDrive :size="13" />
          <span>可用磁盘 {{ appStore.freeDiskGB.toFixed(1) }} GB</span>
        </span>
        <button type="button" class="btn btn-secondary" @click="openImportModal">
          <FolderPlus :size="14" />
          <span>导入本地目录</span>
        </button>
        <button
          type="button"
          class="btn btn-secondary"
          :disabled="modelsStore.loadingLocal"
          @click="handleScan"
        >
          <RefreshCw :size="14" :class="{ spin: modelsStore.loadingLocal }" />
          <span>扫描刷新</span>
        </button>
      </div>
    </div>

    <!-- Tab 1: 本地模型库 -->
    <section v-if="activeTab === 'local'" class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">本地可用模型</h3>
          <p class="section-sub">自动扫描 Hugging Face 缓存目录、手动导入及已融合/转换的模型</p>
        </div>
      </div>

      <div v-if="modelsStore.skippedModels.length > 0" class="banner banner-warn scan-skipped-banner">
        <AlertCircle :size="15" class="banner-icon" />
        <div class="banner-content">
          <div class="scan-skipped-head">
            <div class="scan-skipped-title">
              扫描时已跳过 {{ modelsStore.skippedModels.length }} 个缓存目录：
            </div>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              :disabled="envStore.cleaningCache"
              @click="skippedCleanupOpen = true"
            >
              <Loader2 v-if="envStore.cleaningCache" :size="12" class="spin" />
              <Trash2 v-else :size="12" />
              <span>{{ envStore.cleaningCache ? '清理中…' : '一键清理残缺目录' }}</span>
            </button>
          </div>
          <ul class="scan-skipped-list">
            <li v-for="sk in modelsStore.skippedModels" :key="sk.path">
              <strong>{{ sk.repo_id }}</strong>：{{ sk.reason }}
            </li>
          </ul>
        </div>
      </div>

      <div v-if="skippedCleanupOpen" class="modal-backdrop" @click.self="skippedCleanupOpen = false">
        <div class="modal-dialog" role="dialog" aria-modal="true">
          <div class="modal-header">
            <h3 class="modal-title">清理残缺缓存目录</h3>
            <button type="button" class="btn btn-ghost btn-icon" @click="skippedCleanupOpen = false">
              <X :size="15" />
            </button>
          </div>
          <div class="modal-body">
            <p class="confirm-text">
              确定删除上述 {{ modelsStore.skippedModels.length }} 个下载中断/残缺的缓存目录及锁残留吗？不会删除任何已下载完的有效模型或共享 blobs/。
            </p>
          </div>
          <div class="modal-footer">
            <button type="button" class="btn btn-secondary" @click="skippedCleanupOpen = false">取消</button>
            <button type="button" class="btn btn-danger-solid" @click="confirmCleanSkippedCaches">确认清理</button>
          </div>
        </div>
      </div>

      <div v-if="modelsStore.localModels.length === 0" class="empty-state">
        <div class="empty-state-icon"><Boxes :size="18" /></div>
        <h4 class="empty-state-title">
          {{ envStore.isTorch ? '尚未发现本地 Hugging Face 模型' : '尚未发现本地 MLX 模型' }}
        </h4>
        <p class="empty-state-desc">
          可以从「推荐与搜索」下载适配当前{{ envStore.isTorch ? '显存' : '内存' }}的模型，或点击右上角「导入本地目录」。
        </p>
        <button type="button" class="btn btn-primary" @click="activeTab = 'search'">
          <Sparkles :size="14" />
          <span>浏览推荐模型</span>
        </button>
      </div>

      <div v-else class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>模型标识</th>
              <th>来源</th>
              <th>架构 / 精度</th>
              <th>GGUF 兼容</th>
              <th>体积</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in modelsStore.localModels" :key="m.id">
              <td>
                <div class="model-name">{{ m.repo_id }}</div>
                <div class="path-text">{{ m.local_path }}</div>
              </td>
              <td>
                <span class="badge badge-neutral">{{ formatModelSource(m.source) }}</span>
              </td>
              <td>
                <div class="arch-line">
                  <span class="badge badge-neutral">{{ m.model_type || '未知架构' }}</span>
                  <span
                    class="badge"
                    :class="
                      m.capability === 'vlm'
                        ? 'badge-accent'
                        : m.capability === 'asr' || m.capability === 'tts'
                          ? 'badge-ok'
                          : 'badge-neutral'
                    "
                  >
                    {{
                      m.capability === 'vlm'
                        ? 'VLM 识图'
                        : m.capability === 'asr'
                          ? 'ASR 语音识别'
                          : m.capability === 'tts'
                            ? 'TTS 语音合成'
                            : 'LLM'
                    }}
                  </span>
                  <span v-if="m.capability === 'tts' && m.tts_model_type" class="badge badge-neutral">
                    {{
                      m.tts_model_type === 'custom_voice'
                        ? 'CustomVoice'
                        : m.tts_model_type === 'voice_design'
                          ? 'VoiceDesign'
                          : m.tts_model_type === 'base'
                            ? 'Base'
                            : m.tts_model_type
                    }}
                  </span>
                  <span class="badge badge-accent tabular-nums">
                    {{ formatQuantLabel(m.quant_bits) }}
                  </span>
                  <span
                    v-if="envStore.isTorch && m.format === 'mlx'"
                    class="badge badge-warn"
                    title="MLX 量化/权重格式仅支持在 macOS Apple Silicon 上训练"
                  >
                    仅 macOS MLX 可训练
                  </span>
                </div>
              </td>
              <td>
                <span
                  v-if="!envStore.isTorch && m.native_gguf"
                  class="badge badge-ok"
                  title="支持通过 mlx_lm 原生导出 F16 GGUF"
                >
                  原生 F16 GGUF
                </span>
                <span v-else class="badge badge-neutral" title="导出 GGUF 时需使用通用 llama.cpp 转换链路">
                  需 llama.cpp 转换
                </span>
              </td>
              <td class="tabular-nums">{{ formatBytes(m.size_bytes) }}</td>
              <td>
                <div class="cell-actions">
                  <button
                    type="button"
                    class="btn btn-sm btn-soft"
                    :disabled="
                      m.capability === 'asr' ||
                      m.capability === 'tts' ||
                      (envStore.isTorch && m.format === 'mlx')
                    "
                    :title="
                      m.capability === 'asr' || m.capability === 'tts'
                        ? '语音模型暂不支持微调训练'
                        : envStore.isTorch && m.format === 'mlx'
                          ? '仅 macOS MLX 可训练'
                          : undefined
                    "
                    @click="workbench.openTrainWith({ baseModelId: m.id })"
                  >
                    <Play :size="12" />
                    <span>用于训练</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-secondary"
                    :disabled="m.capability === 'asr' || m.capability === 'tts'"
                    :title="
                      m.capability === 'asr' || m.capability === 'tts'
                        ? '语音模型暂不支持导出'
                        : undefined
                    "
                    @click="workbench.openExportWith({ baseModelId: m.id })"
                  >
                    <FileDown :size="12" />
                    <span>导出</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost"
                    :title="envStore.isTorch ? '在资源管理器中显示' : '在访达中显示'"
                    @click="handleReveal(m.local_path)"
                  >
                    <FolderOpen :size="13" />
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost danger-icon"
                    title="移除模型"
                    @click="openDeleteModal(m)"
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

    <!-- Tab 2: 推荐与搜索 -->
    <template v-else-if="activeTab === 'search'">
      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">精选推荐模型</h3>
            <p class="section-sub">
              全部均为当前平台可直接运行的 safetensors 模型 · 已根据{{ envStore.isTorch ? (envStore.vramGB > 0 ? '显存' : '系统内存') : '统一内存' }}（{{ totalMemGB > 0 ? `${totalMemGB.toFixed(0)} GB` : '检测中' }}）评估适配度
            </p>
          </div>
          <div class="preset-filter-group">
            <button
              type="button"
              class="btn btn-sm"
              :class="presetCapabilityFilter === 'all' ? 'btn-primary' : 'btn-secondary'"
              @click="presetCapabilityFilter = 'all'"
            >
              全部
            </button>
            <button
              type="button"
              class="btn btn-sm"
              :class="presetCapabilityFilter === 'llm' ? 'btn-primary' : 'btn-secondary'"
              @click="presetCapabilityFilter = 'llm'"
            >
              语言对话
            </button>
            <button
              type="button"
              class="btn btn-sm"
              :class="presetCapabilityFilter === 'asr' ? 'btn-primary' : 'btn-secondary'"
              @click="presetCapabilityFilter = 'asr'"
            >
              语音识别 ASR
            </button>
            <button
              type="button"
              class="btn btn-sm"
              :class="presetCapabilityFilter === 'tts' ? 'btn-primary' : 'btn-secondary'"
              @click="presetCapabilityFilter = 'tts'"
            >
              语音合成 TTS
            </button>
          </div>
        </div>
        <div class="panel-body">
          <div class="preset-grid">
            <article v-for="p in filteredPresets" :key="p.repo_id" class="preset-card">
              <div class="preset-head">
                <div>
                  <div class="preset-title">{{ p.title }}</div>
                  <div class="path-text">{{ p.repo_id }}</div>
                </div>
                <span class="badge tabular-nums" :class="presetFitBadge(p).cls">
                  {{ presetFitBadge(p).label }}
                </span>
              </div>
              <p class="preset-desc">{{ p.description }}</p>
              <div class="preset-meta">
                <span v-if="p.capability === 'asr'" class="badge badge-accent">ASR</span>
                <span v-else-if="p.capability === 'tts'" class="badge badge-accent">TTS</span>
                <span class="badge badge-neutral">{{ p.params }}</span>
                <span class="badge badge-accent tabular-nums">{{ formatQuantLabel(p.quant_bits) }}</span>
                <span v-for="t in p.tags?.slice(0, 2)" :key="t" class="badge badge-neutral">{{ t }}</span>
              </div>
              <div class="preset-foot">
                <span class="field-hint tabular-nums">建议内存 ≥ {{ p.min_mem_gb }} GB</span>
                <button
                  v-if="downloadedRepoSet.has(p.repo_id)"
                  type="button"
                  class="btn btn-sm btn-secondary"
                  @click="activeTab = 'local'"
                >
                  已下载，查看库
                </button>
                <button
                  v-else
                  type="button"
                  class="btn btn-sm btn-primary"
                  @click="handleDownload(p.repo_id)"
                >
                  <Download :size="12" />
                  <span>下载模型</span>
                </button>
              </div>
            </article>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">搜索 Hugging Face 模型</h3>
            <p class="section-sub">
              <template v-if="modelsStore.lastSearchQuery">
                当前关键词「{{ modelsStore.lastSearchQuery }}」（按下载量排序）
              </template>
              <template v-else-if="searchCategory === 'text-generation' && !envStore.isTorch">
                留空默认展示 mlx-community 热门语言模型，按下载量排序；体积与内存为估算值
              </template>
              <template v-else>
                按下载量排序；支持语言模型微调/对话、VLM 识图对话，以及已适配的 Qwen3-ASR / Qwen3-TTS 本地语音推理
              </template>
              <template v-if="searchParamRange !== 'all' || searchSizeRange !== 'all'">
                · 参数量/体积筛选最多扫描前 500 个热门候选（无元数据的仓库会被跳过）
              </template>
            </p>
          </div>
          <form class="search-form" @submit.prevent="handleSearch">
            <label class="usable-toggle" title="仅显示 TuneDesk 当前平台可直接入库运行的模型（自动排除 GGUF / ONNX / Whisper / Kokoro 等）">
              <input v-model="onlyUsable" type="checkbox" @change="handleFilterChange" />
              <span>仅看可用模型</span>
            </label>
            <select
              v-model="searchCategory"
              class="select select-sm filter-select"
              title="按模型类别筛选"
              @change="handleFilterChange"
            >
              <option value="all">{{ onlyUsable ? '全部可用类别' : '全部类别' }}</option>
              <optgroup label="TuneDesk 可直接运行">
                <option value="text-generation">语言 / 对话模型</option>
                <option value="image-text-to-text">识图对话 (VLM)</option>
                <option value="automatic-speech-recognition">语音识别 (Qwen3-ASR)</option>
                <option value="text-to-speech">语音合成 (Qwen3-TTS)</option>
              </optgroup>
              <template v-if="!onlyUsable">
                <optgroup label="其他文本任务（暂不可直用）">
                  <option value="text2text-generation">文本到文本生成</option>
                  <option value="fill-mask">掩码填充</option>
                  <option value="summarization">文本摘要</option>
                  <option value="translation">机器翻译</option>
                  <option value="question-answering">抽取式问答</option>
                  <option value="table-question-answering">表格问答</option>
                  <option value="text-classification">文本分类</option>
                  <option value="token-classification">序列标注 / NER</option>
                  <option value="zero-shot-classification">零样本分类</option>
                  <option value="feature-extraction">向量嵌入 (Embedding)</option>
                  <option value="sentence-similarity">句向量 / 相似度</option>
                </optgroup>
                <optgroup label="其他多模态与视觉（暂不可直用）">
                  <option value="visual-question-answering">视觉问答 (VQA)</option>
                  <option value="document-question-answering">文档问答 / 解析</option>
                  <option value="video-text-to-text">视频理解</option>
                  <option value="any-to-any">全模态 (Any-to-Any)</option>
                  <option value="text-to-image">文生图</option>
                  <option value="image-to-image">图生图 / 编辑</option>
                  <option value="image-to-text">图生文 / Caption</option>
                  <option value="object-detection">目标检测</option>
                  <option value="image-segmentation">图像分割</option>
                  <option value="image-classification">图像分类</option>
                  <option value="depth-estimation">深度估计</option>
                  <option value="zero-shot-image-classification">零样本图像分类</option>
                  <option value="image-feature-extraction">图像特征提取</option>
                  <option value="keypoint-detection">关键点检测</option>
                </optgroup>
                <optgroup label="其他音频、视频与 3D（暂不可直用）">
                  <option value="text-to-audio">文生音频 / 音效 / 音乐</option>
                  <option value="audio-classification">音频分类</option>
                  <option value="audio-to-audio">音频转换 / 分离</option>
                  <option value="text-to-video">文生视频</option>
                  <option value="image-to-video">图生视频</option>
                  <option value="video-classification">视频分类</option>
                  <option value="text-to-3d">文生 3D</option>
                  <option value="image-to-3d">图生 3D</option>
                  <option value="tabular-classification">表格分类</option>
                  <option value="tabular-regression">表格回归</option>
                  <option value="reinforcement-learning">强化学习</option>
                  <option value="graph-ml">图机器学习</option>
                  <option value="robotics">机器人 / VLA</option>
                </optgroup>
              </template>
            </select>
            <select
              v-model="searchParamRange"
              class="select select-sm filter-select filter-select-sm"
              title="按参数量筛选"
              @change="handleFilterChange"
            >
              <option value="all">全部参数量</option>
              <option value="le1b">≤ 1B</option>
              <option value="1b_4b">1B ~ 4B</option>
              <option value="4b_9b">4B ~ 9B</option>
              <option value="9b_20b">9B ~ 20B</option>
              <option value="gt20b">&gt; 20B</option>
            </select>
            <select
              v-model="searchSizeRange"
              class="select select-sm filter-select filter-select-sm"
              title="按估算下载体积筛选"
              @change="handleFilterChange"
            >
              <option value="all">全部体积</option>
              <option value="lt2g">&lt; 2 GB</option>
              <option value="2_6g">2 ~ 6 GB</option>
              <option value="6_12g">6 ~ 12 GB</option>
              <option value="gt12g">&gt; 12 GB</option>
            </select>
            <div class="search-input-wrap">
              <Search :size="13" class="search-icon" />
              <input
                v-model="searchQuery"
                type="text"
                class="input input-sm search-input"
                :class="{ 'has-clear': Boolean(searchQuery) }"
                placeholder="留空浏览全部热门，或搜 Qwen / DeepSeek"
              />
              <button
                v-if="searchQuery"
                type="button"
                class="search-clear-btn"
                title="清空并返回默认热门列表"
                @click="handleClearSearch"
              >
                <X :size="12" />
              </button>
            </div>
            <button
              type="submit"
              class="btn btn-sm btn-primary"
              :disabled="modelsStore.searching"
            >
              <Loader2 v-if="modelsStore.searching" :size="12" class="spin" />
              <span>{{ modelsStore.searching ? '加载中…' : '搜索' }}</span>
            </button>
          </form>
        </div>

        <div v-if="modelsStore.searching && modelsStore.searchResults.length === 0" class="empty-state">
          <div class="empty-state-icon"><Loader2 :size="18" class="spin" /></div>
          <h4 class="empty-state-title">正在加载模型列表…</h4>
          <p class="empty-state-desc">正在从 Hugging Face / 镜像获取模型与参数规模信息。</p>
        </div>

        <div v-else-if="modelsStore.searchResults.length === 0" class="empty-state">
          <div class="empty-state-icon">
            <AlertCircle v-if="modelsStore.searchError" :size="18" />
            <Search v-else :size="18" />
          </div>
          <h4 class="empty-state-title">
            {{
              modelsStore.searchError
                ? '加载模型列表失败'
                : modelsStore.searchHasLoaded
                  ? '未找到匹配的模型'
                  : '输入关键词或直接点「搜索」浏览热门模型'
            }}
          </h4>
          <template v-if="modelsStore.searchError">
            <p class="empty-state-desc">{{ modelsStore.searchError.userMessage }}</p>
            <button type="button" class="btn btn-sm btn-primary" @click="handleSearch">
              <RefreshCw :size="12" />
              <span>重试加载</span>
            </button>
          </template>
          <template v-else>
            <p v-if="modelsStore.lastSearchQuery" class="empty-state-desc">
              请尝试更短的关键词，或清空搜索查看默认热门模型列表。
            </p>
            <p v-else-if="envStore.isTorch" class="empty-state-desc">
              建议搜索标准 Hugging Face safetensors 仓库，如 <code>Qwen/Qwen2.5-0.5B-Instruct</code> 或 <code>Qwen/Qwen2.5-1.5B-Instruct</code>。
            </p>
            <p v-else class="empty-state-desc">
              建议搜索 <code>Qwen3</code>、<code>DeepSeek</code> 或清空搜索浏览 <code>mlx-community</code> 热门量化模型。
            </p>
            <button
              v-if="modelsStore.lastSearchQuery || !onlyUsable || searchParamRange !== 'all' || searchSizeRange !== 'all' || searchCategory !== 'text-generation'"
              type="button"
              class="btn btn-sm btn-secondary"
              @click="handleResetAllFilters"
            >
              重置筛选，浏览热门语言模型
            </button>
          </template>
        </div>

        <template v-else>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>模型 / 类型</th>
                  <th>下载大小</th>
                  <th>预计内存</th>
                  <th>推荐程度</th>
                  <th>下载 / 点赞</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="item in modelsStore.searchResults" :key="item.repo_id">
                  <td>
                    <div class="repo-row">
                      <span class="model-name">{{ item.repo_id }}</span>
                      <span
                        class="badge"
                        :class="formatModelCategory(item.pipeline_tag, item.tags).cls"
                      >
                        {{ formatModelCategory(item.pipeline_tag, item.tags).label }}
                      </span>
                      <span v-if="item.gated" class="badge badge-warn" title="需要配置已获授权的 HF Token">
                        <Lock :size="10" />
                        受限
                      </span>
                    </div>
                    <div class="field-hint">
                      作者：{{ item.author || '—' }}
                      <template v-if="item.params_total > 0"> · 参数 {{ formatParamsCount(item.params_total) }}</template>
                      <template v-if="item.quant_bits > 0"> · {{ item.quant_bits }}-bit</template>
                    </div>
                  </td>
                  <td class="tabular-nums nowrap-cell">
                    <span v-if="item.est_size_bytes > 0" title="基于 safetensors 参数元信息估算，实际以下载预查为准">
                      ≈ {{ formatBytes(item.est_size_bytes) }}
                    </span>
                    <span v-else class="field-hint">未知</span>
                  </td>
                  <td class="tabular-nums nowrap-cell">
                    <template v-if="item.est_size_bytes > 0">
                      <template
                        v-if="!assessHFModelCompatibility(item.repo_id, item.pipeline_tag, item.tags, envStore.isTorch).usable"
                      >
                        <div class="field-hint">—</div>
                      </template>
                      <template
                        v-else-if="
                          assessHFModelCompatibility(item.repo_id, item.pipeline_tag, item.tags, envStore.isTorch).capability === 'asr' ||
                          assessHFModelCompatibility(item.repo_id, item.pipeline_tag, item.tags, envStore.isTorch).capability === 'tts'
                        "
                      >
                        <div class="mem-est-main">
                          推理 ≈ {{ estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).inferGB.toFixed(1) }} GB
                        </div>
                        <div class="field-hint">仅语音推理</div>
                      </template>
                      <template v-else>
                        <div class="mem-est-main">
                          微调 ≈ {{ estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).trainGB.toFixed(1) }} GB
                        </div>
                        <div class="field-hint">
                          推理 ≈ {{ estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).inferGB.toFixed(1) }} GB
                        </div>
                      </template>
                    </template>
                    <span v-else class="field-hint">—</span>
                  </td>
                  <td class="nowrap-cell">
                    <span
                      class="badge"
                      :class="estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).cls"
                      :title="estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).detail"
                    >
                      {{ estimateHFModelFit(item.est_size_bytes, item.repo_id, item.tags, totalMemGB, envStore.isTorch, item.pipeline_tag).label }}
                    </span>
                  </td>
                  <td class="tabular-nums nowrap-cell">
                    <div class="mem-est-main">{{ formatCount(item.downloads) }}</div>
                    <div class="like-cell field-hint">
                      <Heart :size="11" />
                      {{ formatCount(item.likes) }}
                    </div>
                  </td>
                  <td class="nowrap-cell">
                    <button
                      v-if="downloadedRepoSet.has(item.repo_id)"
                      type="button"
                      class="btn btn-sm btn-secondary"
                      @click="activeTab = 'local'"
                    >
                      已下载
                    </button>
                    <button
                      v-else-if="!assessHFModelCompatibility(item.repo_id, item.pipeline_tag, item.tags, envStore.isTorch).usable"
                      type="button"
                      class="btn btn-sm btn-secondary"
                      disabled
                      :title="assessHFModelCompatibility(item.repo_id, item.pipeline_tag, item.tags, envStore.isTorch).detail"
                    >
                      不可直用
                    </button>
                    <button
                      v-else
                      type="button"
                      class="btn btn-sm btn-primary"
                      @click="handleDownload(item.repo_id)"
                    >
                      <Download :size="12" />
                      <span>下载</span>
                    </button>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div class="pagination-bar">
            <div class="field-hint tabular-nums">
              第 {{ modelsStore.searchPage }} 页 · 本页 {{ modelsStore.searchResults.length }} 条
              <template v-if="modelsStore.searching"> · 正在加载…</template>
            </div>
            <div class="pagination-actions">
              <select
                v-model.number="pageSize"
                class="select select-sm page-size-select"
                :disabled="modelsStore.searching"
                @change="handlePageSizeChange"
              >
                <option :value="10">10 条/页</option>
                <option :value="20">20 条/页</option>
                <option :value="50">50 条/页</option>
              </select>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="modelsStore.searching || modelsStore.searchPage <= 1"
                @click="handleSearchPage(modelsStore.searchPage - 1)"
              >
                上一页
              </button>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="modelsStore.searching || !modelsStore.searchHasMore"
                @click="handleSearchPage(modelsStore.searchPage + 1)"
              >
                下一页
              </button>
            </div>
          </div>
        </template>
      </section>
    </template>

    <!-- Tab 3: 下载队列 -->
    <section v-else-if="activeTab === 'queue'" class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">模型下载队列</h3>
          <p class="section-sub">下载完成后会自动扫描并加入本地模型库；中途取消不影响已完成分片缓存，移除记录不会删除磁盘缓存</p>
        </div>
        <button
          v-if="modelsStore.hasFinishedDownloads"
          type="button"
          class="btn btn-sm btn-secondary"
          @click="modelsStore.clearFinishedDownloads()"
        >
          <Trash2 :size="12" />
          <span>清空已结束</span>
        </button>
      </div>

      <div v-if="downloadList.length === 0" class="empty-state">
        <div class="empty-state-icon"><Download :size="18" /></div>
        <h4 class="empty-state-title">当前没有下载任务</h4>
        <p class="empty-state-desc">前往「推荐与搜索」选择一个模型后，下载进度将在此处实时展示。</p>
        <button type="button" class="btn btn-primary" @click="activeTab = 'search'">
          去挑选模型
        </button>
      </div>

      <div v-else class="panel-body queue-list">
        <div v-for="item in downloadList" :key="item.taskId" class="queue-item">
          <div class="queue-head">
            <div>
              <div class="model-name">{{ item.repoId }}</div>
              <div class="field-hint">{{ item.message || '准备中…' }}</div>
            </div>
            <div class="queue-head-right">
              <span
                class="badge"
                :class="{
                  'badge-accent': item.status === 'running',
                  'badge-ok': item.status === 'completed' && !isDownloadUnrecognized(item),
                  'badge-warn': item.status === 'canceled' || isDownloadUnrecognized(item),
                  'badge-err': item.status === 'failed',
                }"
              >
                {{
                  item.status === 'running'
                    ? item.progress >= 0.99
                      ? '校验/落盘中'
                      : '下载中'
                    : isDownloadUnrecognized(item)
                      ? '已完成（未入库）'
                      : item.status === 'completed'
                        ? '已完成'
                        : item.status === 'canceled'
                          ? '已取消'
                          : '失败'
                }}
              </span>
              <span class="pct-label tabular-nums">{{ Math.round(item.progress * 100) }}%</span>
              <button
                v-if="item.status === 'running'"
                type="button"
                class="btn btn-sm btn-danger"
                @click="handleCancelDownload(item.taskId)"
              >
                <X :size="12" />
                <span>取消</span>
              </button>
              <button
                v-else
                type="button"
                class="btn btn-sm btn-ghost"
                title="仅从列表移除，不删除磁盘分片缓存"
                @click="modelsStore.removeDownload(item.taskId)"
              >
                <Trash2 :size="12" />
                <span>移除</span>
              </button>
            </div>
          </div>
          <div class="progress-track">
            <div
              class="progress-fill"
              :class="{
                ok: item.status === 'completed' && !isDownloadUnrecognized(item),
                warn: item.status === 'canceled' || isDownloadUnrecognized(item),
                err: item.status === 'failed',
              }"
              :style="{ width: `${Math.max(0, Math.min(100, Math.round(item.progress * 100)))}%` }"
            />
          </div>
        </div>
      </div>
    </section>

    <!-- Tab 4: HF 转 MLX -->
    <template v-else>
      <section class="panel">
        <div class="panel-header">
          <div>
            <h3 class="section-title">Hugging Face 权重转 MLX 格式</h3>
            <p class="section-sub">将本地 safetensors / Hugging Face 模型转换为 Apple Silicon 原生 MLX 格式（属于互斥重任务）</p>
          </div>
        </div>
        <div class="panel-body form-stack">
          <div v-if="appStore.freeDiskGB > 0 && appStore.freeDiskGB < 15" class="banner banner-warn">
            <HardDrive :size="15" class="banner-icon" />
            <div class="banner-content">
              当前可用磁盘空间偏紧（{{ appStore.freeDiskGB.toFixed(1) }} GB），转换过程需要额外写入目标模型体积的空间，请留意磁盘余量。
            </div>
          </div>

          <div class="form-field">
            <label class="field-label">源模型目录</label>
            <div class="input-row">
              <input
                v-model="convertForm.source_path"
                type="text"
                class="input font-mono"
                placeholder="选择包含 config.json 与权重文件的本地目录"
              />
              <button type="button" class="btn btn-secondary" @click="pickConvertSource">
                选择目录
              </button>
            </div>
          </div>

          <div class="form-grid-2">
            <div class="form-field">
              <label class="field-label">输出目录（留空则写入默认产物目录）</label>
              <div class="input-row">
                <input
                  v-model="convertForm.output_dir"
                  type="text"
                  class="input font-mono"
                  placeholder="默认自动生成"
                />
                <button type="button" class="btn btn-secondary" @click="pickConvertOutput">
                  浏览
                </button>
              </div>
            </div>
            <div class="form-field">
              <label class="field-label">本地模型库标识名称</label>
              <input
                v-model="convertForm.repo_id"
                type="text"
                class="input"
                placeholder="例如 converted/qwen2.5-7b-4bit"
              />
            </div>
          </div>

          <div class="convert-options">
            <label class="checkbox-label">
              <input v-model="convertForm.quantize" type="checkbox" />
              <span>同时进行量化压缩（推荐，显著降低显存占用）</span>
            </label>
            <div v-if="convertForm.quantize" class="qbits-group">
              <span class="field-label">量化位数</span>
              <select v-model.number="convertForm.q_bits" class="select select-sm qbits-select">
                <option :value="4">4-bit（推荐）</option>
                <option :value="8">8-bit（更接近原精度）</option>
              </select>
            </div>
          </div>

          <div class="form-actions">
            <button
              type="button"
              class="btn btn-primary"
              :disabled="isConverting || !convertForm.source_path.trim()"
              @click="submitConvert"
            >
              <Loader2 v-if="isConverting" :size="14" class="spin" />
              <RefreshCw v-else :size="14" />
              <span>{{ isConverting ? '正在转换…' : '开始转换' }}</span>
            </button>
          </div>
        </div>
      </section>

      <LogPanel
        :logs="convertLogs"
        title="转换实时日志"
        empty-text="启动 HF 转 MLX 后，转换与量化日志将在此实时显示。"
        max-height="240px"
      />
    </template>

    <!-- 导入本地模型目录弹窗 -->
    <div v-if="importOpen" class="modal-backdrop" @click.self="!importing && (importOpen = false)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">{{ envStore.isTorch ? '导入本地模型目录' : '导入本地 MLX 模型目录' }}</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="importing"
            @click="importOpen = false"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">模型目录路径</label>
            <div class="input-row">
              <input
                v-model="importDir"
                type="text"
                class="input font-mono"
                placeholder="请选择包含 config.json 的模型目录"
              />
              <button type="button" class="btn btn-secondary" @click="pickImportDir">浏览</button>
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">显示别名（可选）</label>
            <input
              v-model="importAlias"
              type="text"
              class="input"
              placeholder="例如 local/my-qwen-4bit"
            />
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="importOpen = false">取消</button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="!importDir.trim() || importing"
            @click="submitImport"
          >
            <Loader2 v-if="importing" :size="14" class="spin" />
            <span>{{ importing ? '导入中…' : '确认导入' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 删除模型确认弹窗 -->
    <div v-if="deleteTarget" class="modal-backdrop" @click.self="!deleting && (deleteTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">移除模型确认</h3>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="deleting"
            @click="deleteTarget = null"
          >
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            确定要移除模型 <strong>{{ deleteTarget.repo_id }}</strong> 吗？
          </p>
          <div v-if="linkedAdapterCount > 0" class="banner banner-warn">
            <div class="banner-content">
              当前有 <strong>{{ linkedAdapterCount }}</strong> 个 LoRA Adapter 关联此基座模型，删除后这些 Adapter 的基座引用将被清空，需重新指定基座模型方可对比或导出。
            </div>
          </div>
          <label class="checkbox-label">
            <input v-model="deleteFiles" type="checkbox" />
            <span>同时删除磁盘上的模型文件（释放 {{ formatBytes(deleteTarget.size_bytes) }}，不可恢复）</span>
          </label>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteTarget = null">取消</button>
          <button
            type="button"
            class="btn btn-danger-solid"
            :disabled="deleting"
            @click="confirmDelete"
          >
            <Loader2 v-if="deleting" :size="14" class="spin" />
            <span>{{ deleting ? '正在移除…' : '确认移除' }}</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.disk-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 0 9px;
  height: 30px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  font-size: 12px;
  color: var(--text-secondary);
}

.model-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.arch-line {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.preset-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
  gap: 12px;
}

.preset-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 13px 14px;
  border-radius: var(--radius-panel);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
}

.preset-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.preset-title {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.preset-desc {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.5;
  flex: 1;
}

.preset-meta {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}

.preset-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-top: 6px;
  border-top: 1px solid #e6ebf2;
}

.search-form {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 6px;
}

.filter-select {
  width: 158px;
}

.filter-select-sm {
  width: 112px;
}

.search-input-wrap {
  position: relative;
  width: 240px;
}

.search-icon {
  position: absolute;
  left: 9px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--text-secondary);
  pointer-events: none;
}

.search-input {
  padding-left: 28px;
}

.search-input.has-clear {
  padding-right: 26px;
}

.search-clear-btn {
  position: absolute;
  right: 7px;
  top: 50%;
  transform: translateY(-50%);
  width: 18px;
  height: 18px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
}

.search-clear-btn:hover {
  background: rgba(28, 35, 45, 0.08);
  color: var(--text-primary);
}

.repo-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.nowrap-cell {
  white-space: nowrap;
}

.mem-est-main {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-primary);
}

.pagination-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 16px;
  border-top: 1px solid var(--border-default);
  background: var(--bg-topbar);
  flex-wrap: wrap;
}

.pagination-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.page-size-select {
  width: 104px;
}

.like-cell {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--text-secondary);
}

.queue-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.queue-item {
  padding: 12px 14px;
  border-radius: var(--radius-control);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.queue-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.queue-head-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.pct-label {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
  min-width: 36px;
  text-align: right;
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.convert-options {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding: 10px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.qbits-group {
  display: flex;
  align-items: center;
  gap: 8px;
}

.qbits-select {
  width: 140px;
}

.form-actions {
  display: flex;
  justify-content: flex-end;
}

.confirm-text {
  margin: 0;
  font-size: 13px;
  color: var(--text-primary);
}

.scan-skipped-banner {
  margin: 12px 16px 0;
}

.scan-skipped-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 4px;
}

.scan-skipped-title {
  font-weight: 600;
}

.scan-skipped-list {
  margin: 0;
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 12.5px;
}

.preset-filter-group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.usable-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-primary);
  white-space: nowrap;
  cursor: pointer;
  padding: 0 4px;
}

.usable-toggle input {
  accent-color: var(--accent);
  cursor: pointer;
}
</style>
