<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Eye,
  FileUp,
  FolderOpen,
  FolderPlus,
  GitMerge,
  Loader2,
  Pencil,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import {
  formatDatasetFormat,
  formatPercent,
  formatTime,
} from '@/lib/format'
import {
  isWailsRuntimeAvailable,
  offFileDrop,
  onFileDrop,
  wailsApi,
  type DatasetRecord,
  type TokenStats,
} from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useDatasetsStore } from '@/stores/datasets'
import { useModelsStore } from '@/stores/models'

const datasetsStore = useDatasetsStore()
const modelsStore = useModelsStore()
const workbench = useWorkbench()

// 导入与校验状态
const dragOver = ref(false)
const pendingFilePath = ref('')
const importName = ref('')
const trainPct = ref(90)
const validPct = ref(10)
const testPct = ref(0)
const seed = ref(42)
const skipInvalid = ref(true)
const importing = ref(false)

// 导入目录弹窗
const dirModalOpen = ref(false)
const dirPath = ref('')
const dirName = ref('')

// 分析与模板预览
const selectedDatasetId = ref('')
const selectedModelPath = ref('')
const maxSeqLength = ref(2048)

// 合并待处理样本弹窗
const mergeTarget = ref<DatasetRecord | null>(null)
const mergeNewName = ref('')
const mergeTrainPct = ref(90)
const mergeValidPct = ref(10)
const mergeTestPct = ref(0)
const mergeSeed = ref(42)
const merging = ref(false)

// 重命名弹窗
const renameTarget = ref<DatasetRecord | null>(null)
const renameValue = ref('')
const renaming = ref(false)

// 删除确认弹窗
const deleteTarget = ref<DatasetRecord | null>(null)
const deleteFiles = ref(true)
const deleting = ref(false)

const selectedDataset = computed<DatasetRecord | null>(
  () => datasetsStore.datasets.find((d) => d.id === selectedDatasetId.value) ?? null,
)

const selectedStats = computed<TokenStats | null>(() => {
  if (!selectedDatasetId.value) return null
  const cached = datasetsStore.tokenStatsByDataset[selectedDatasetId.value]
  if (cached) return cached
  const raw = selectedDataset.value?.token_stats_json
  if (!raw) return null
  try {
    return JSON.parse(raw) as TokenStats
  } catch {
    return null
  }
})

const ratioSum = computed(
  () => Number(trainPct.value || 0) + Number(validPct.value || 0) + Number(testPct.value || 0),
)

const mergeRatioSum = computed(
  () =>
    Number(mergeTrainPct.value || 0) +
    Number(mergeValidPct.value || 0) +
    Number(mergeTestPct.value || 0),
)

watch(selectedDatasetId, () => {
  datasetsStore.templatePreviews = []
})

onMounted(async () => {
  onFileDrop((_x, _y, paths) => {
    dragOver.value = false
    if (!paths || paths.length === 0) return
    const candidate = paths.find((p) => /\.jsonl?$/i.test(p)) || paths[0]
    void validatePath(candidate)
  }, true)

  await Promise.all([datasetsStore.loadDatasets(), modelsStore.scanAndList()])
  if (!selectedDatasetId.value && datasetsStore.datasets.length > 0) {
    selectedDatasetId.value = datasetsStore.datasets[0].id
  }
  if (!selectedModelPath.value && modelsStore.localModels.length > 0) {
    selectedModelPath.value = modelsStore.localModels[0].local_path
  }
})

onUnmounted(() => {
  offFileDrop()
})

async function pickAndValidateFile(): Promise<void> {
  try {
    const path = await wailsApi.dialog.selectFile('选择待校验的 JSONL 数据文件', ['*.jsonl', '*.json'])
    if (!path) return
    await validatePath(path)
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择文件失败', 'err')
  }
}

async function validatePath(path: string): Promise<void> {
  pendingFilePath.value = path
  const base = path.split('/').filter(Boolean).pop()?.replace(/\.jsonl?$/i, '') || '新数据集'
  if (!importName.value) {
    importName.value = base
  }
  await datasetsStore.validateFile(path)
}

async function handleDrop(ev: DragEvent): Promise<void> {
  dragOver.value = false
  const file = ev.dataTransfer?.files?.[0] as (File & { path?: string }) | undefined
  if (file?.path) {
    await validatePath(file.path)
    return
  }
  if (!isWailsRuntimeAvailable()) {
    workbench.notify('当前浏览环境未提供拖拽绝对路径，请点击「选择 JSONL 文件」导入', 'warn')
  }
}

async function handleExportCleanCopy(): Promise<void> {
  if (!pendingFilePath.value) return
  try {
    const dest = await wailsApi.dialog.saveFile(
      '导出合法 JSONL 副本',
      `${importName.value || 'dataset'}-clean.jsonl`,
      ['*.jsonl'],
    )
    if (!dest) return
    const res = await datasetsStore.exportCleanCopy(pendingFilePath.value, dest)
    if (res) {
      workbench.notify(`已导出合法副本：保留 ${res.kept} 条，过滤 ${res.dropped} 条异常行`, 'ok')
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '导出合法副本失败', 'err')
  }
}

async function handleImportSingle(): Promise<void> {
  if (!pendingFilePath.value || !datasetsStore.validationReport) return
  if (ratioSum.value !== 100) {
    workbench.notify('训练 / 验证 / 测试切分比例之和必须等于 100%', 'warn')
    return
  }
  if (!importName.value.trim()) {
    workbench.notify('请填写数据集名称', 'warn')
    return
  }
  importing.value = true
  try {
    const rec = await datasetsStore.importSingleFile({
      name: importName.value.trim(),
      srcPath: pendingFilePath.value,
      trainPct: Number(trainPct.value),
      validPct: Number(validPct.value),
      testPct: Number(testPct.value),
      seed: Number(seed.value),
      skipInvalid: skipInvalid.value,
    })
    if (rec) {
      selectedDatasetId.value = rec.id
      pendingFilePath.value = ''
      importName.value = ''
      datasetsStore.clearValidation()
      workbench.notify(`数据集「${rec.name}」导入成功`, 'ok')
    }
  } finally {
    importing.value = false
  }
}

async function pickImportDir(): Promise<void> {
  try {
    const path = await wailsApi.dialog.selectDirectory('选择包含 train.jsonl 的数据集目录')
    if (!path) return
    dirPath.value = path
    if (!dirName.value) {
      dirName.value = path.split('/').filter(Boolean).pop() || '已导入数据集'
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function submitImportDir(): Promise<void> {
  if (!dirPath.value.trim() || !dirName.value.trim()) return
  importing.value = true
  try {
    const rec = await datasetsStore.importDirectory(dirName.value.trim(), dirPath.value.trim())
    if (rec) {
      dirModalOpen.value = false
      dirPath.value = ''
      dirName.value = ''
      selectedDatasetId.value = rec.id
      workbench.notify(`已导入目录数据集「${rec.name}」`, 'ok')
    }
  } finally {
    importing.value = false
  }
}

async function handleComputeStats(): Promise<void> {
  if (!selectedDatasetId.value || !selectedModelPath.value) {
    workbench.notify('请先选择数据集与用于分词的本地模型', 'warn')
    return
  }
  const stats = await datasetsStore.computeTokenStats(
    selectedDatasetId.value,
    selectedModelPath.value,
    Number(maxSeqLength.value) || 2048,
  )
  if (stats) {
    workbench.notify('Token 长度分布计算完成', 'ok')
  }
}

async function handlePreviewTemplate(): Promise<void> {
  if (!selectedDatasetId.value || !selectedModelPath.value) {
    workbench.notify('请先选择数据集与本地模型 Tokenizer', 'warn')
    return
  }
  await datasetsStore.previewChatTemplate(selectedDatasetId.value, selectedModelPath.value, 5)
}

function openMergeModal(ds: DatasetRecord): void {
  mergeTarget.value = ds
  mergeNewName.value = `${ds.name}-v2`
  mergeTrainPct.value = 90
  mergeValidPct.value = 10
  mergeTestPct.value = 0
  mergeSeed.value = 42
}

async function confirmMerge(): Promise<void> {
  if (!mergeTarget.value) return
  if (mergeRatioSum.value !== 100) {
    workbench.notify('合并切分比例之和必须等于 100%', 'warn')
    return
  }
  if (!mergeNewName.value.trim()) {
    workbench.notify('请填写新版本数据集名称', 'warn')
    return
  }
  merging.value = true
  try {
    const rec = await datasetsStore.mergePending({
      datasetId: mergeTarget.value.id,
      newName: mergeNewName.value.trim(),
      trainPct: Number(mergeTrainPct.value),
      validPct: Number(mergeValidPct.value),
      testPct: Number(mergeTestPct.value),
      seed: Number(mergeSeed.value),
    })
    if (rec) {
      selectedDatasetId.value = rec.id
      mergeTarget.value = null
      workbench.notify(`已生成新版本数据集「${rec.name}」`, 'ok')
    }
  } finally {
    merging.value = false
  }
}

function openRenameModal(ds: DatasetRecord): void {
  renameTarget.value = ds
  renameValue.value = ds.name
}

async function confirmRename(): Promise<void> {
  if (!renameTarget.value) return
  const nextName = renameValue.value.trim()
  if (!nextName) {
    workbench.notify('请填写数据集名称', 'warn')
    return
  }
  if (nextName === renameTarget.value.name) {
    renameTarget.value = null
    return
  }
  renaming.value = true
  try {
    const updated = await datasetsStore.renameDataset(renameTarget.value.id, nextName)
    if (updated) {
      renameTarget.value = null
      workbench.notify(`已重命名为「${updated.name}」`, 'ok')
    }
  } finally {
    renaming.value = false
  }
}

async function handleReveal(path: string): Promise<void> {
  try {
    await wailsApi.revealInFinder(path)
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '无法打开访达', 'err')
  }
}

async function confirmDelete(): Promise<void> {
  if (!deleteTarget.value) return
  deleting.value = true
  try {
    const ok = await datasetsStore.deleteDataset(deleteTarget.value.id, deleteFiles.value)
    if (ok) {
      if (selectedDatasetId.value === deleteTarget.value.id) {
        selectedDatasetId.value = datasetsStore.datasets[0]?.id ?? ''
      }
      deleteTarget.value = null
      workbench.notify('已删除数据集', 'ok')
    }
  } finally {
    deleting.value = false
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="datasetsStore.error" @dismiss="datasetsStore.clearError()" />

    <!-- 导入与校验区 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">导入与校验 JSONL 数据集</h3>
          <p class="section-sub">支持 messages（多轮对话）、text（纯文本）与 prompt_completion（问答对）三种 mlx-lm 格式</p>
        </div>
        <div class="page-toolbar-group">
          <button type="button" class="btn btn-secondary" @click="dirModalOpen = true">
            <FolderPlus :size="14" />
            <span>导入已有目录</span>
          </button>
          <button type="button" class="btn btn-primary" @click="pickAndValidateFile">
            <FileUp :size="14" />
            <span>选择 JSONL 文件</span>
          </button>
        </div>
      </div>

      <div class="panel-body form-stack">
        <div
          class="drop-zone"
          :class="{ active: dragOver }"
          @dragover.prevent="dragOver = true"
          @dragleave.prevent="dragOver = false"
          @drop.prevent="handleDrop"
        >
          <Upload :size="18" class="drop-icon" />
          <div class="drop-text">
            <strong>拖入 .jsonl 文件到此校验，或点击上方「选择 JSONL 文件」</strong>
            <span>系统将逐行检测 JSON 语法、字段完整性与格式一致性，并提供错误行号定位与合法副本导出</span>
          </div>
          <div v-if="pendingFilePath" class="path-text pending-path">
            当前文件：{{ pendingFilePath }}
          </div>
        </div>

        <div v-if="datasetsStore.validating" class="banner banner-info">
          <Loader2 :size="15" class="spin banner-icon" />
          <div class="banner-content">正在逐行校验数据集格式…</div>
        </div>

        <!-- 校验报告 -->
        <template v-if="datasetsStore.validationReport">
          <div class="kpi-strip">
            <div class="kpi-card">
              <div class="kpi-label">识别格式</div>
              <div class="kpi-value kpi-sm">
                {{ formatDatasetFormat(datasetsStore.validationReport.format_type) }}
              </div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">总行数</div>
              <div class="kpi-value">{{ datasetsStore.validationReport.total_lines }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">合法样本</div>
              <div class="kpi-value ok-text">{{ datasetsStore.validationReport.valid_lines }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">异常行</div>
              <div
                class="kpi-value"
                :class="datasetsStore.validationReport.errors?.length ? 'err-text' : 'ok-text'"
              >
                {{ datasetsStore.validationReport.errors?.length || 0 }}
              </div>
            </div>
          </div>

          <div
            v-if="datasetsStore.validationReport.errors?.length"
            class="error-table-box"
          >
            <div class="error-table-head">
              <div class="err-title">
                <AlertTriangle :size="14" />
                <span>发现 {{ datasetsStore.validationReport.errors.length }} 行异常数据</span>
              </div>
              <button type="button" class="btn btn-sm btn-secondary" @click="handleExportCleanCopy">
                导出合法副本
              </button>
            </div>
            <div class="table-wrap err-scroll">
              <table class="data-table">
                <thead>
                  <tr>
                    <th style="width: 72px">行号</th>
                    <th style="width: 240px">异常原因</th>
                    <th>原始内容片段</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in datasetsStore.validationReport.errors" :key="`${row.line}-${row.reason}`">
                    <td class="tabular-nums">第 {{ row.line }} 行</td>
                    <td class="err-text">{{ row.reason }}</td>
                    <td class="font-mono raw-cell">{{ row.raw }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
          <div v-else class="banner banner-ok">
            <CheckCircle2 :size="15" class="banner-icon" />
            <div class="banner-content">所有非空行均通过格式校验，可以直接切分并导入。</div>
          </div>

          <div class="import-config-box">
            <div class="form-grid">
              <div class="form-field">
                <label class="field-label">数据集名称</label>
                <input v-model="importName" type="text" class="input" placeholder="例如 客服问答-v1" />
              </div>
              <div class="form-field">
                <label class="field-label">训练集 (%)</label>
                <input v-model.number="trainPct" type="number" min="1" max="100" class="input tabular-nums" />
              </div>
              <div class="form-field">
                <label class="field-label">验证集 (%)</label>
                <input v-model.number="validPct" type="number" min="0" max="99" class="input tabular-nums" />
              </div>
              <div class="form-field">
                <label class="field-label">测试集 (%)</label>
                <input v-model.number="testPct" type="number" min="0" max="99" class="input tabular-nums" />
              </div>
              <div class="form-field">
                <label class="field-label">随机种子</label>
                <input v-model.number="seed" type="number" class="input tabular-nums" />
              </div>
            </div>

            <div class="import-foot">
              <div class="page-toolbar-group">
                <label class="checkbox-label">
                  <input v-model="skipInvalid" type="checkbox" />
                  <span>导入时自动跳过异常行</span>
                </label>
                <span class="badge" :class="ratioSum === 100 ? 'badge-ok' : 'badge-warn'">
                  比例合计 {{ ratioSum }}%
                </span>
              </div>
              <div class="page-toolbar-group">
                <button
                  type="button"
                  class="btn btn-secondary"
                  @click="datasetsStore.clearValidation(); pendingFilePath = ''"
                >
                  取消
                </button>
                <button
                  type="button"
                  class="btn btn-primary"
                  :disabled="importing || ratioSum !== 100 || !importName.trim()"
                  @click="handleImportSingle"
                >
                  <Loader2 v-if="importing" :size="14" class="spin" />
                  <span>{{ importing ? '导入中…' : '切分并导入数据集' }}</span>
                </button>
              </div>
            </div>
          </div>
        </template>
      </div>
    </section>

    <!-- 已导入数据集列表 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">数据集仓库</h3>
          <p class="section-sub">点击行可分析 Token 分布与 Chat Template 渲染；来自聊天页修正的数据会先写入待合并队列</p>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-secondary"
          :disabled="datasetsStore.loading"
          @click="datasetsStore.loadDatasets()"
        >
          <RefreshCw :size="12" :class="{ spin: datasetsStore.loading }" />
          <span>刷新</span>
        </button>
      </div>

      <div v-if="datasetsStore.datasets.length === 0" class="empty-state">
        <div class="empty-state-icon"><Database :size="18" /></div>
        <h4 class="empty-state-title">还没有可用数据集</h4>
        <p class="empty-state-desc">请先选择并校验一个 JSONL 文件，或直接导入已切分好的目录。</p>
      </div>

      <div v-else class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>名称</th>
              <th>格式</th>
              <th>训练 / 验证 / 测试</th>
              <th>待合并修正</th>
              <th>创建时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="ds in datasetsStore.datasets"
              :key="ds.id"
              :class="{ 'row-selected': ds.id === selectedDatasetId }"
              @click="selectedDatasetId = ds.id"
            >
              <td>
                <div class="ds-name">{{ ds.name }}</div>
                <div class="path-text">{{ ds.dir_path }}</div>
              </td>
              <td>
                <span class="badge badge-neutral">{{ formatDatasetFormat(ds.format_type) }}</span>
              </td>
              <td class="tabular-nums">
                {{ ds.train_count }} / {{ ds.valid_count }} / {{ ds.test_count }}
              </td>
              <td>
                <button
                  v-if="ds.pending_count > 0"
                  type="button"
                  class="btn btn-sm btn-soft"
                  @click.stop="openMergeModal(ds)"
                >
                  <GitMerge :size="12" />
                  <span class="tabular-nums">{{ ds.pending_count }} 条待合并</span>
                </button>
                <span v-else class="field-hint">无</span>
              </td>
              <td class="tabular-nums field-hint ds-time">{{ formatTime(ds.created_at) }}</td>
              <td>
                <div class="cell-actions ds-actions" @click.stop>
                  <button
                    type="button"
                    class="btn btn-sm btn-secondary"
                    @click="selectedDatasetId = ds.id"
                  >
                    <BarChart3 :size="12" />
                    <span>分析</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost"
                    title="重命名数据集"
                    @click="openRenameModal(ds)"
                  >
                    <Pencil :size="13" />
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost"
                    title="在访达中显示"
                    @click="handleReveal(ds.dir_path)"
                  >
                    <FolderOpen :size="13" />
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost danger-icon"
                    title="删除数据集"
                    @click="deleteTarget = ds; deleteFiles = true"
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

    <!-- Token 分布与模板预览 -->
    <section v-if="selectedDataset" class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">Token 分布与模板预览 — {{ selectedDataset.name }}</h3>
          <p class="section-sub">使用目标基座模型的 Tokenizer 计算长度分位与超长截断比例</p>
        </div>
        <button
          v-if="selectedDataset.pending_count > 0"
          type="button"
          class="btn btn-sm btn-primary"
          @click="openMergeModal(selectedDataset)"
        >
          <GitMerge :size="13" />
          <span>合并并生成新版本数据集</span>
        </button>
      </div>

      <div class="panel-body form-stack">
        <div class="analyze-controls">
          <div class="form-field analyze-model">
            <label class="field-label">分词器模型（Tokenizer）</label>
            <select v-model="selectedModelPath" class="select">
              <option value="" disabled>请选择本地模型</option>
              <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.local_path">
                {{ m.repo_id }}
              </option>
            </select>
          </div>
          <div class="form-field analyze-seq">
            <label class="field-label">最大序列长度（max_seq_length）</label>
            <input v-model.number="maxSeqLength" type="number" min="128" step="128" class="input tabular-nums" />
          </div>
          <div class="analyze-btns">
            <button
              type="button"
              class="btn btn-secondary"
              :disabled="datasetsStore.analyzing || !selectedModelPath"
              @click="handleComputeStats"
            >
              <BarChart3 :size="14" />
              <span>计算 Token 分布</span>
            </button>
            <button
              type="button"
              class="btn btn-soft"
              :disabled="datasetsStore.analyzing || !selectedModelPath"
              @click="handlePreviewTemplate"
            >
              <Eye :size="14" />
              <span>预览模板渲染</span>
            </button>
          </div>
        </div>

        <template v-if="selectedStats">
          <div class="kpi-strip">
            <div class="kpi-card">
              <div class="kpi-label">样本数</div>
              <div class="kpi-value">{{ selectedStats.count }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">最短 / 均值</div>
              <div class="kpi-value kpi-sm">{{ selectedStats.min }} / {{ Math.round(selectedStats.mean) }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">中位数 (P50)</div>
              <div class="kpi-value">{{ selectedStats.p50 }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">95 分位 (P95)</div>
              <div class="kpi-value">{{ selectedStats.p95 }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">最长样本</div>
              <div class="kpi-value">{{ selectedStats.max }}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">超长占比 (&gt;{{ selectedStats.max_seq }})</div>
              <div
                class="kpi-value"
                :class="selectedStats.over_limit_ratio > 0.1 ? 'warn-text' : 'ok-text'"
              >
                {{ formatPercent(selectedStats.over_limit_ratio) }}
              </div>
              <div class="kpi-sub tabular-nums">{{ selectedStats.over_limit_count }} 条将被截断</div>
            </div>
          </div>

          <div class="truncation-bar-wrap">
            <div class="progress-track">
              <div
                class="progress-fill"
                :class="selectedStats.over_limit_ratio > 0.1 ? 'warn' : 'ok'"
                :style="{ width: `${Math.min(100, Math.round(selectedStats.over_limit_ratio * 100))}%` }"
              />
            </div>
            <span v-if="selectedStats.used_fallback_template" class="badge badge-warn">
              该模型未内置 chat_template，已回退至通用模板
            </span>
          </div>
        </template>

        <div v-if="datasetsStore.templatePreviews.length > 0" class="preview-list">
          <div class="field-label">Chat Template 渲染预览（前 {{ datasetsStore.templatePreviews.length }} 条）</div>
          <div
            v-for="item in datasetsStore.templatePreviews"
            :key="`${item.index}-${item.line}`"
            class="preview-card"
          >
            <div class="preview-head">
              <span class="badge badge-neutral tabular-nums">第 {{ item.line }} 行</span>
              <span class="badge badge-accent tabular-nums">{{ item.token_count }} Tokens</span>
              <span v-if="item.used_fallback" class="badge badge-warn">回退模板</span>
              <span v-if="item.warning" class="field-hint warn-text">{{ item.warning }}</span>
            </div>
            <pre class="mono-box">{{ item.rendered }}</pre>
          </div>
        </div>
      </div>
    </section>

    <!-- 导入已有目录弹窗 -->
    <div v-if="dirModalOpen" class="modal-backdrop" @click.self="!importing && (dirModalOpen = false)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">导入已有数据集目录</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="dirModalOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">数据集目录（须包含 train.jsonl）</label>
            <div class="input-row">
              <input v-model="dirPath" type="text" class="input font-mono" placeholder="请选择本地目录" />
              <button type="button" class="btn btn-secondary" @click="pickImportDir">浏览</button>
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">显示名称</label>
            <input v-model="dirName" type="text" class="input" placeholder="例如 微调数据集-导入" />
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="dirModalOpen = false">取消</button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="!dirPath.trim() || !dirName.trim() || importing"
            @click="submitImportDir"
          >
            确认导入
          </button>
        </div>
      </div>
    </div>

    <!-- 合并待处理修正样本弹窗 -->
    <div v-if="mergeTarget" class="modal-backdrop" @click.self="!merging && (mergeTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">合并并生成新版本数据集</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="mergeTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="banner banner-info">
            <div class="banner-content">
              将 <strong>{{ mergeTarget.name }}</strong> 原有样本与 <strong>{{ mergeTarget.pending_count }}</strong> 条修正样本合并为全新版本，不会修改原数据集文件。
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">新版本数据集名称</label>
            <input v-model="mergeNewName" type="text" class="input" />
          </div>
          <div class="form-grid-3">
            <div class="form-field">
              <label class="field-label">训练集 (%)</label>
              <input v-model.number="mergeTrainPct" type="number" class="input tabular-nums" />
            </div>
            <div class="form-field">
              <label class="field-label">验证集 (%)</label>
              <input v-model.number="mergeValidPct" type="number" class="input tabular-nums" />
            </div>
            <div class="form-field">
              <label class="field-label">测试集 (%)</label>
              <input v-model.number="mergeTestPct" type="number" class="input tabular-nums" />
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">随机种子</label>
            <input v-model.number="mergeSeed" type="number" class="input tabular-nums" />
          </div>
          <span class="badge" :class="mergeRatioSum === 100 ? 'badge-ok' : 'badge-warn'">
            切分比例合计 {{ mergeRatioSum }}%
          </span>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="mergeTarget = null">取消</button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="merging || mergeRatioSum !== 100 || !mergeNewName.trim()"
            @click="confirmMerge"
          >
            <Loader2 v-if="merging" :size="14" class="spin" />
            <span>{{ merging ? '合并中…' : '生成新版本' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 重命名弹窗 -->
    <div v-if="renameTarget" class="modal-backdrop" @click.self="!renaming && (renameTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true" @keydown.esc="!renaming && (renameTarget = null)">
        <div class="modal-header">
          <h3 class="modal-title">重命名数据集</h3>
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
            <label class="field-label">新名称（仅修改显示名称，不影响磁盘目录与历史训练）</label>
            <input
              v-model="renameValue"
              type="text"
              class="input"
              placeholder="例如 客服问答-v1"
              @keyup.enter="confirmRename"
            />
          </div>
        </div>
        <div class="modal-footer">
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="renaming"
            @click="renameTarget = null"
          >
            取消
          </button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="renaming || !renameValue.trim()"
            @click="confirmRename"
          >
            <Loader2 v-if="renaming" :size="14" class="spin" />
            <span>{{ renaming ? '保存中…' : '保存名称' }}</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 删除确认弹窗 -->
    <div v-if="deleteTarget" class="modal-backdrop" @click.self="!deleting && (deleteTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除数据集</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">确定删除数据集 <strong>{{ deleteTarget.name }}</strong> 吗？</p>
          <label class="checkbox-label">
            <input v-model="deleteFiles" type="checkbox" />
            <span>同时删除本地数据集目录及 JSONL 文件（不可恢复）</span>
          </label>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteTarget = null">取消</button>
          <button type="button" class="btn btn-danger-solid" :disabled="deleting" @click="confirmDelete">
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

.drop-zone {
  --wails-drop-target: drop;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 6px;
  padding: 20px 16px;
  border-radius: var(--radius-panel);
  border: 1px dashed #c4cddb;
  background: var(--bg-surface);
  transition: border-color 0.14s ease, background-color 0.14s ease;
}

.drop-zone.active {
  border-color: var(--accent);
  background: var(--accent-soft);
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

.pending-path {
  margin-top: 4px;
}

.kpi-sm {
  font-size: 13px;
}

.ok-text {
  color: var(--status-ok);
}

.warn-text {
  color: var(--status-warn);
}

.err-text {
  color: var(--status-err);
}

.error-table-box {
  border: 1px solid #f4c1c3;
  border-radius: var(--radius-control);
  overflow: hidden;
}

.error-table-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 12px;
  background: var(--status-err-bg);
}

.err-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--status-err);
}

.err-scroll {
  max-height: 220px;
  overflow-y: auto;
}

.raw-cell {
  font-size: 11.5px;
  color: var(--text-secondary);
  word-break: break-all;
}

.import-config-box {
  padding: 13px 14px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.import-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.ds-name {
  font-weight: 600;
  color: var(--text-primary);
}

.ds-time {
  white-space: nowrap;
}

.ds-actions {
  flex-wrap: nowrap;
  white-space: nowrap;
}

.row-selected {
  background: var(--accent-soft) !important;
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.analyze-controls {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  flex-wrap: wrap;
}

.analyze-model {
  flex: 1;
  min-width: 240px;
}

.analyze-seq {
  width: 190px;
}

.analyze-btns {
  display: flex;
  gap: 8px;
}

.truncation-bar-wrap {
  display: flex;
  align-items: center;
  gap: 12px;
}

.preview-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.preview-card {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.preview-head {
  display: flex;
  align-items: center;
  gap: 6px;
}

.confirm-text {
  margin: 0;
  font-size: 13px;
}
</style>
