<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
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
  basenamePath,
  formatBytes,
  formatCount,
  formatModelSource,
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
const searchQuery = ref('mlx-community Qwen')
const searchQueryTouched = ref(false)
const downloadList = computed(() => Object.values(modelsStore.downloads).reverse())
const downloadedRepoSet = computed(() => new Set(modelsStore.localModels.map((m) => m.repo_id)))

watch(
  () => envStore.isTorch,
  (isTorch) => {
    if (isTorch && activeTab.value === 'convert') {
      activeTab.value = 'local'
    }
    if (!searchQueryTouched.value) {
      searchQuery.value = isTorch ? 'Qwen/Qwen2.5-0.5B-Instruct' : 'mlx-community Qwen'
    }
  },
  { immediate: true },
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
  workbench.notify('已完成本地模型库扫描', 'ok')
}

async function handleSearch(): Promise<void> {
  const q = searchQuery.value.trim()
  if (!q) return
  await modelsStore.searchHF(q, 24)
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
                    :disabled="envStore.isTorch && m.format === 'mlx'"
                    :title="envStore.isTorch && m.format === 'mlx' ? '仅 macOS MLX 可训练' : undefined"
                    @click="workbench.openTrainWith({ baseModelId: m.id })"
                  >
                    <Play :size="12" />
                    <span>用于训练</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-secondary"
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
              已根据当前{{ envStore.isTorch ? (envStore.vramGB > 0 ? '显存' : '系统内存') : '统一内存' }}（{{ totalMemGB > 0 ? `${totalMemGB.toFixed(0)} GB` : '检测中' }}）评估适配度
            </p>
          </div>
        </div>
        <div class="panel-body">
          <div class="preset-grid">
            <article v-for="p in modelsStore.presets" :key="p.repo_id" class="preset-card">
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
            <p class="section-sub">优先使用当前设置的镜像端点，下载为并行轻任务，不阻塞训练</p>
          </div>
          <form class="search-form" @submit.prevent="handleSearch">
            <div class="search-input-wrap">
              <Search :size="13" class="search-icon" />
              <input
                v-model="searchQuery"
                type="text"
                class="input input-sm search-input"
                :placeholder="
                  envStore.isTorch
                    ? '输入 HF 仓库名或关键词，如 Qwen/Qwen2.5-0.5B-Instruct'
                    : '输入关键词，如 mlx-community Qwen2.5'
                "
                @input="searchQueryTouched = true"
              />
            </div>
            <button
              type="submit"
              class="btn btn-sm btn-primary"
              :disabled="modelsStore.searching || !searchQuery.trim()"
            >
              <Loader2 v-if="modelsStore.searching" :size="12" class="spin" />
              <span>{{ modelsStore.searching ? '搜索中…' : '搜索' }}</span>
            </button>
          </form>
        </div>

        <div v-if="modelsStore.searchResults.length === 0" class="empty-state">
          <div class="empty-state-icon"><Search :size="18" /></div>
          <h4 class="empty-state-title">输入关键词搜索更多模型</h4>
          <p v-if="envStore.isTorch" class="empty-state-desc">
            建议搜索标准 Hugging Face safetensors 仓库，如 <code>Qwen/Qwen2.5-0.5B-Instruct</code> 或 <code>Qwen/Qwen2.5-1.5B-Instruct</code>。
          </p>
          <p v-else class="empty-state-desc">
            建议搜索包含 <code>mlx-community</code> 的 4-bit / 8-bit 量化仓库以获得更佳速度与内存表现。
          </p>
        </div>

        <div v-else class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>仓库 ID</th>
                <th>任务类型</th>
                <th>下载量</th>
                <th>点赞</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in modelsStore.searchResults" :key="item.repo_id">
                <td>
                  <div class="repo-row">
                    <span class="model-name">{{ item.repo_id }}</span>
                    <span v-if="item.gated" class="badge badge-warn" title="需要配置已获授权的 HF Token">
                      <Lock :size="10" />
                      受限仓库
                    </span>
                  </div>
                  <div class="field-hint">作者：{{ item.author || '—' }}</div>
                </td>
                <td><span class="badge badge-neutral">{{ item.pipeline_tag || '通用' }}</span></td>
                <td class="tabular-nums">{{ formatCount(item.downloads) }}</td>
                <td class="tabular-nums">
                  <span class="like-cell">
                    <Heart :size="12" />
                    {{ formatCount(item.likes) }}
                  </span>
                </td>
                <td>
                  <button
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
      </section>
    </template>

    <!-- Tab 3: 下载队列 -->
    <section v-else-if="activeTab === 'queue'" class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">模型下载队列</h3>
          <p class="section-sub">下载完成后会自动扫描并加入本地模型库；中途取消不影响已完成分片缓存</p>
        </div>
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
                  'badge-ok': item.status === 'completed',
                  'badge-warn': item.status === 'canceled',
                  'badge-err': item.status === 'failed',
                }"
              >
                {{
                  item.status === 'running'
                    ? '下载中'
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
            </div>
          </div>
          <div class="progress-track">
            <div
              class="progress-fill"
              :class="{
                ok: item.status === 'completed',
                warn: item.status === 'canceled',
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
  gap: 6px;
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

.repo-row {
  display: flex;
  align-items: center;
  gap: 6px;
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
</style>
