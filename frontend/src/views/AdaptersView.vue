<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  Check,
  Copy,
  FileDown,
  FolderOpen,
  FolderPlus,
  GitFork,
  Layers,
  Loader2,
  Merge,
  Save,
  Scale,
  Trash2,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import {
  basenamePath,
  copyToClipboard,
  formatBytes,
  formatDurationMs,
  formatTime,
} from '@/lib/format'
import { parseTaskConflict, wailsApi, type AdapterRecord, type CheckpointInfo } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useTasksStore } from '@/stores/tasks'
import { useTrainStore } from '@/stores/train'

const envStore = useEnvStore()
const modelsStore = useModelsStore()
const trainStore = useTrainStore()
const tasksStore = useTasksStore()
const workbench = useWorkbench()

const selectedAdapterId = ref('')
const editName = ref('')
const editNotes = ref('')
const savingMeta = ref(false)

// 导入外部 Adapter
const importOpen = ref(false)
const importForm = ref({
  name: '',
  base_model_id: '',
  dir_path: '',
  notes: '',
})
const importing = ref(false)

// 删除确认
const deleteAdapterTarget = ref<AdapterRecord | null>(null)
const deleteAdapterFiles = ref(true)
const deleteCkptTarget = ref<{ adapter: AdapterRecord; filename: string } | null>(null)
const deleting = ref(false)

// 检查点排序与仅保留 Top 3 清理
const ckptSortMode = ref<'metric' | 'step'>('metric')
const pruneOpen = ref(false)
const pruneKeepFinal = ref(true)
const pruning = ref(false)

// 同屏对比
const compareForm = ref({
  base_model_id: '',
  checkpoint: '',
  system_prompt: '',
  prompt: '请用简洁中文解释什么是 LoRA 微调，以及它在 Apple Silicon 上有什么优势。',
  temperature: 0.7,
  max_tokens: 512,
})
const comparePromptTouched = ref(false)
watch(
  () => envStore.isTorch,
  (isTorch) => {
    if (!comparePromptTouched.value) {
      compareForm.value.prompt = isTorch
        ? '请用简洁中文解释什么是 LoRA 微调，以及它在本地 GPU 上有什么优势。'
        : '请用简洁中文解释什么是 LoRA 微调，以及它在 Apple Silicon 上有什么优势。'
    }
  },
  { immediate: true },
)
const copiedSide = ref<'base' | 'adapter' | ''>('')

// 融合弹窗
const fuseOpen = ref(false)
const fuseForm = ref({
  base_model_id: '',
  checkpoint: '',
  output_name: '',
  output_dir: '',
  dequantize: false,
})
const lastFuseTaskId = ref('')
const fusing = ref(false)

watch(
  () => tasksStore.activeTask,
  (active) => {
    if (active?.kind === 'fuse') {
      lastFuseTaskId.value = active.id
    }
  },
  { immediate: true },
)

const selectedAdapter = computed<AdapterRecord | null>(
  () => trainStore.adapters.find((a) => a.id === selectedAdapterId.value) ?? null,
)

const hasCheckpointMetrics = computed<boolean>(() =>
  Boolean(selectedAdapter.value?.checkpoints?.some((c) => c.val_loss != null && !c.is_final)),
)

const rankedCheckpointsCount = computed<number>(() =>
  (selectedAdapter.value?.checkpoints ?? []).filter(
    (c) => !c.is_final && c.val_loss != null && (c.rank ?? 0) > 0,
  ).length,
)

const prunableCount = computed<number>(() =>
  (selectedAdapter.value?.checkpoints ?? []).filter(
    (c) => !c.is_final && c.val_loss != null && (c.rank ?? 0) > 3,
  ).length,
)

const finalCheckpointName = computed<string>(() => {
  const found = selectedAdapter.value?.checkpoints?.find((c) => c.is_final)
  return found?.filename || 'adapters.safetensors'
})

const sortedCheckpoints = computed<CheckpointInfo[]>(() => {
  const list = [...(selectedAdapter.value?.checkpoints ?? [])]
  if (ckptSortMode.value === 'metric' && hasCheckpointMetrics.value) {
    return list.sort((a, b) => {
      if (a.is_final !== b.is_final) return a.is_final ? 1 : -1
      const aRanked = a.val_loss != null && (a.rank ?? 0) > 0
      const bRanked = b.val_loss != null && (b.rank ?? 0) > 0
      if (aRanked !== bRanked) return aRanked ? -1 : 1
      if (aRanked && bRanked) {
        const ra = a.rank ?? Number.MAX_SAFE_INTEGER
        const rb = b.rank ?? Number.MAX_SAFE_INTEGER
        if (ra !== rb) return ra - rb
      }
      if (a.step !== b.step) return a.step - b.step
      return a.filename.localeCompare(b.filename)
    })
  }
  return list.sort((a, b) => {
    if (a.is_final !== b.is_final) return a.is_final ? 1 : -1
    if (a.step !== b.step) return a.step - b.step
    return a.filename.localeCompare(b.filename)
  })
})

const prunePlan = computed(() => {
  const ckpts = selectedAdapter.value?.checkpoints ?? []
  const toKeep: CheckpointInfo[] = []
  const toDelete: CheckpointInfo[] = []
  for (const c of ckpts) {
    if (c.is_final) {
      if (!pruneKeepFinal.value && rankedCheckpointsCount.value > 0) {
        toDelete.push(c)
      } else {
        toKeep.push(c)
      }
      continue
    }
    if (c.val_loss != null && (c.rank ?? 0) > 3) {
      toDelete.push(c)
    } else {
      toKeep.push(c)
    }
  }
  const sortPlan = (items: CheckpointInfo[]) =>
    [...items].sort((a, b) => {
      if (a.is_final !== b.is_final) return a.is_final ? 1 : -1
      const aRank = a.rank ?? Number.MAX_SAFE_INTEGER
      const bRank = b.rank ?? Number.MAX_SAFE_INTEGER
      if (aRank !== bRank) return aRank - bRank
      return a.step - b.step
    })
  const freedBytes = toDelete.reduce((sum, item) => sum + (item.size_bytes || 0), 0)
  return {
    toKeep: sortPlan(toKeep),
    toDelete: sortPlan(toDelete),
    freedBytes,
  }
})

function checkpointOptionLabel(ckpt: CheckpointInfo): string {
  if (ckpt.val_loss != null && (ckpt.rank ?? 0) > 0) {
    return `${ckpt.filename} · val ${ckpt.val_loss.toFixed(4)} (#${ckpt.rank})`
  }
  if (ckpt.is_final) {
    return `${ckpt.filename}（最终权重）`
  }
  return ckpt.filename
}

const isFusing = computed(
  () => fusing.value || tasksStore.activeTask?.kind === 'fuse',
)

const fuseLogs = computed(() => {
  if (tasksStore.activeTask?.kind === 'fuse') {
    return tasksStore.logsByTask[tasksStore.activeTask.id] ?? []
  }
  if (lastFuseTaskId.value) {
    return tasksStore.logsByTask[lastFuseTaskId.value] ?? []
  }
  return []
})

const compareStageText = computed(() => {
  const memLabel = envStore.isTorch ? '显存' : '统一内存'
  if (trainStore.compareStage === 'adapter' || tasksStore.compareStage === 'adapter') {
    return `阶段 2/2：正在加载 LoRA 适配器并生成回复（顺序执行以节省${memLabel}）…`
  }
  return `阶段 1/2：正在运行基座模型推理（顺序执行以节省${memLabel}）…`
})

function syncSelectedAdapter(adapter: AdapterRecord | null): void {
  if (!adapter) {
    editName.value = ''
    editNotes.value = ''
    return
  }
  editName.value = adapter.name
  editNotes.value = adapter.notes || ''
  compareForm.value.base_model_id = adapter.base_model_id || modelsStore.localModels[0]?.id || ''
  compareForm.value.checkpoint = adapter.best_checkpoint || ''
}

function selectAdapter(adapter: AdapterRecord): void {
  selectedAdapterId.value = adapter.id
  ckptSortMode.value = adapter.checkpoints?.some((c) => c.val_loss != null && !c.is_final)
    ? 'metric'
    : 'step'
  syncSelectedAdapter(adapter)
}

onMounted(async () => {
  await Promise.all([trainStore.loadAdapters(), modelsStore.scanAndList()])
  if (trainStore.adapters.length > 0) {
    selectAdapter(trainStore.adapters[0])
  }
})

async function handleSaveMeta(): Promise<void> {
  if (!selectedAdapter.value || !editName.value.trim()) return
  savingMeta.value = true
  try {
    const ok = await trainStore.updateAdapterMeta(
      selectedAdapter.value.id,
      editName.value.trim(),
      editNotes.value.trim(),
    )
    if (ok) workbench.notify('已保存 Adapter 名称与备注', 'ok')
  } finally {
    savingMeta.value = false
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

function openImportModal(): void {
  importForm.value = {
    name: '',
    base_model_id: modelsStore.localModels[0]?.id || '',
    dir_path: '',
    notes: '',
  }
  importOpen.value = true
}

async function pickImportDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory(
      envStore.isTorch
        ? '选择包含 adapter_model.safetensors 的 PEFT 目录'
        : '选择包含 adapters.safetensors 的目录',
    )
    if (dir) {
      importForm.value.dir_path = dir
      if (!importForm.value.name) {
        importForm.value.name = basenamePath(dir) || '外部 Adapter'
      }
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function submitImport(): Promise<void> {
  if (!importForm.value.dir_path.trim() || !importForm.value.name.trim()) return
  importing.value = true
  try {
    const rec = await trainStore.importExternalAdapter(
      importForm.value.name.trim(),
      importForm.value.base_model_id,
      importForm.value.dir_path.trim(),
      importForm.value.notes.trim(),
    )
    if (rec) {
      importOpen.value = false
      selectAdapter(rec)
      workbench.notify(`已导入 Adapter：${rec.name}`, 'ok')
    }
  } finally {
    importing.value = false
  }
}

async function confirmDeleteAdapter(): Promise<void> {
  if (!deleteAdapterTarget.value) return
  deleting.value = true
  try {
    const ok = await trainStore.deleteAdapter(deleteAdapterTarget.value.id, deleteAdapterFiles.value)
    if (ok) {
      const next = trainStore.adapters[0] ?? null
      selectedAdapterId.value = next?.id ?? ''
      syncSelectedAdapter(next)
      deleteAdapterTarget.value = null
      workbench.notify('已删除 Adapter', 'ok')
    }
  } finally {
    deleting.value = false
  }
}

async function confirmDeleteCheckpoint(): Promise<void> {
  if (!deleteCkptTarget.value) return
  deleting.value = true
  try {
    const ok = await trainStore.deleteAdapterCheckpoint(
      deleteCkptTarget.value.adapter.id,
      deleteCkptTarget.value.filename,
    )
    if (ok) {
      deleteCkptTarget.value = null
      workbench.notify('已删除检查点文件', 'ok')
    }
  } finally {
    deleting.value = false
  }
}

function openPruneModal(): void {
  pruneKeepFinal.value = true
  pruneOpen.value = true
}

async function confirmPruneTop3(): Promise<void> {
  if (!selectedAdapter.value || prunePlan.value.toDelete.length === 0) return
  pruning.value = true
  try {
    const res = await trainStore.pruneCheckpointsKeepTop(
      selectedAdapter.value.id,
      3,
      pruneKeepFinal.value,
    )
    if (res) {
      pruneOpen.value = false
      if (selectedAdapter.value) {
        syncSelectedAdapter(selectedAdapter.value)
      }
      if (res.deleted.length > 0) {
        workbench.notify(
          `已清理 ${res.deleted.length} 个检查点，释放 ${formatBytes(res.freed_bytes)}`,
          'ok',
        )
      } else {
        workbench.notify('没有需要清理的检查点', 'info')
      }
    }
  } finally {
    pruning.value = false
  }
}

async function runCompare(): Promise<void> {
  if (!selectedAdapter.value) return
  if (!compareForm.value.base_model_id) {
    workbench.notify('请先选择用于对比的基座模型', 'warn')
    return
  }
  if (!compareForm.value.prompt.trim()) {
    workbench.notify('请输入测试提示词', 'warn')
    return
  }
  const res = await trainStore.compareBaseVsLoRA({
    base_model_id: compareForm.value.base_model_id,
    adapter_id: selectedAdapter.value.id,
    checkpoint: compareForm.value.checkpoint,
    system_prompt: compareForm.value.system_prompt.trim(),
    prompt: compareForm.value.prompt.trim(),
    temperature: Number(compareForm.value.temperature),
    max_tokens: Number(compareForm.value.max_tokens),
  })
  if (res) {
    workbench.notify('基座与 LoRA 对比完成', 'ok')
    return
  }
  const conflict = parseTaskConflict(trainStore.error)
  if (conflict) {
    trainStore.clearError()
    workbench.resolveConflict(conflict, () => runCompare())
  }
}

async function copyCompareOutput(side: 'base' | 'adapter', text: string): Promise<void> {
  const ok = await copyToClipboard(text)
  if (ok) {
    copiedSide.value = side
    window.setTimeout(() => {
      if (copiedSide.value === side) copiedSide.value = ''
    }, 1600)
  }
}

function openFuseModal(checkpoint = ''): void {
  if (!selectedAdapter.value) return
  fuseForm.value = {
    base_model_id: selectedAdapter.value.base_model_id || modelsStore.localModels[0]?.id || '',
    checkpoint: checkpoint || selectedAdapter.value.best_checkpoint || '',
    output_name: `${selectedAdapter.value.name}-fused`,
    output_dir: '',
    dequantize: false,
  }
  fuseOpen.value = true
}

async function pickFuseOutputDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择融合模型输出目录')
    if (dir) fuseForm.value.output_dir = dir
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function submitFuse(): Promise<void> {
  if (!selectedAdapter.value) return
  if (!fuseForm.value.base_model_id) {
    workbench.notify('请选择基座模型', 'warn')
    return
  }
  fusing.value = true
  try {
    const tid = await trainStore.startFuse({
      base_model_id: fuseForm.value.base_model_id,
      adapter_id: selectedAdapter.value.id,
      checkpoint: fuseForm.value.checkpoint,
      output_dir: fuseForm.value.output_dir.trim(),
      output_name: fuseForm.value.output_name.trim(),
      dequantize: fuseForm.value.dequantize,
    })
    if (tid) {
      if (tasksStore.activeTask?.kind === 'fuse') {
        lastFuseTaskId.value = tasksStore.activeTask.id
      }
      fuseOpen.value = false
      workbench.notify(
        envStore.isTorch
          ? '已开始融合为独立 HF 模型，完成后将自动出现在本地模型库'
          : '已开始融合独立 MLX 模型，完成后将自动出现在本地模型库',
        'info',
      )
      return
    }
    const conflict = parseTaskConflict(trainStore.error)
    if (conflict) {
      trainStore.clearError()
      workbench.resolveConflict(conflict, () => submitFuse())
    }
  } finally {
    fusing.value = false
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="trainStore.error" @dismiss="trainStore.clearError()" />

    <div class="page-toolbar">
      <div>
        <h3 class="section-title">LoRA Adapter 与检查点管理</h3>
        <p class="section-sub">
          {{
            envStore.isTorch
              ? '管理微调权重、重命名与备注、执行基座 vs LoRA 同屏对比或融合为独立 HF 模型'
              : '管理微调权重、重命名与备注、执行基座 vs LoRA 同屏对比或融合为独立 MLX 模型'
          }}
        </p>
      </div>
      <button type="button" class="btn btn-secondary" @click="openImportModal">
        <FolderPlus :size="14" />
        <span>导入外部 Adapter</span>
      </button>
    </div>

    <div v-if="trainStore.adapters.length === 0" class="panel empty-state">
      <div class="empty-state-icon"><Layers :size="18" /></div>
      <h4 class="empty-state-title">尚未生成任何 LoRA Adapter</h4>
      <p class="empty-state-desc">完成一次微调训练后，权重与检查点会自动登记在此，也可直接导入外部目录。</p>
      <button type="button" class="btn btn-primary" @click="openImportModal">
        <FolderPlus :size="14" />
        <span>导入外部 Adapter</span>
      </button>
    </div>

    <div v-else class="adapter-layout">
      <!-- 左侧列表 -->
      <aside class="panel adapter-list-panel">
        <div class="panel-header">
          <span class="section-title">Adapter 列表</span>
          <span class="badge badge-neutral tabular-nums">{{ trainStore.adapters.length }}</span>
        </div>
        <div class="adapter-list">
          <button
            v-for="a in trainStore.adapters"
            :key="a.id"
            type="button"
            class="adapter-item"
            :class="{ active: a.id === selectedAdapterId }"
            @click="selectAdapter(a)"
          >
            <div class="adapter-item-head">
              <span class="adapter-item-name">{{ a.name }}</span>
              <span class="badge badge-neutral tabular-nums">{{ a.checkpoints?.length || 0 }}</span>
            </div>
            <div class="adapter-item-meta">
              <span>
                {{ a.base_model_name || '未绑定基座' }}
                <template v-if="envStore.isTorch && a.format"> · {{ a.format.toUpperCase() }}</template>
              </span>
              <span class="tabular-nums">{{ formatBytes(a.size_bytes) }}</span>
            </div>
          </button>
        </div>
      </aside>

      <!-- 右侧详情 -->
      <div v-if="selectedAdapter" class="adapter-detail">
        <!-- 元信息与操作 -->
        <section class="panel">
          <div class="panel-header">
            <div>
              <h3 class="section-title">{{ selectedAdapter.name }}</h3>
              <p class="path-text">{{ selectedAdapter.adapter_path }}</p>
            </div>
            <div class="page-toolbar-group">
              <button type="button" class="btn btn-sm btn-soft" @click="openFuseModal()">
                <Merge :size="13" />
                <span>{{ envStore.isTorch ? '融合为独立 HF 模型' : '融合为独立 MLX 模型' }}</span>
              </button>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                @click="workbench.openExportWith({ baseModelId: selectedAdapter.base_model_id, adapterId: selectedAdapter.id, checkpoint: selectedAdapter.best_checkpoint })"
              >
                <FileDown :size="13" />
                <span>导出 GGUF</span>
              </button>
              <button
                type="button"
                class="btn btn-sm btn-ghost"
                :title="envStore.isTorch ? '在资源管理器中显示' : '在访达中显示'"
                @click="handleReveal(selectedAdapter.adapter_path)"
              >
                <FolderOpen :size="13" />
              </button>
              <button
                type="button"
                class="btn btn-sm btn-ghost danger-icon"
                title="删除 Adapter"
                @click="deleteAdapterTarget = selectedAdapter; deleteAdapterFiles = true"
              >
                <Trash2 :size="13" />
              </button>
            </div>
          </div>

          <div class="panel-body form-stack">
            <div class="form-grid-2">
              <div class="form-field">
                <label class="field-label">显示名称</label>
                <input v-model="editName" type="text" class="input" />
              </div>
              <div class="form-field">
                <label class="field-label">创建信息</label>
                <div class="meta-readonly tabular-nums">
                  {{ formatTime(selectedAdapter.created_at) }} · 总体积 {{ formatBytes(selectedAdapter.size_bytes) }}
                </div>
              </div>
            </div>
            <div class="form-field">
              <label class="field-label">备注说明</label>
              <textarea
                v-model="editNotes"
                class="textarea"
                rows="2"
                placeholder="记录数据版本、效果观察或推荐采样参数…"
              />
            </div>
            <div class="meta-save-row">
              <button
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="savingMeta || !editName.trim()"
                @click="handleSaveMeta"
              >
                <Save :size="12" />
                <span>{{ savingMeta ? '保存中…' : '保存名称与备注' }}</span>
              </button>
            </div>
          </div>
        </section>

        <!-- 检查点表 -->
        <section class="panel">
          <div class="panel-header">
            <div class="ckpt-header-meta">
              <h3 class="section-title">权重检查点</h3>
              <span class="field-hint tabular-nums">共 {{ selectedAdapter.checkpoints?.length || 0 }} 个文件</span>
            </div>
            <div class="page-toolbar-group">
              <div v-if="hasCheckpointMetrics" class="segmented" role="group" aria-label="检查点排序方式">
                <button
                  type="button"
                  class="segmented-item"
                  :class="{ active: ckptSortMode === 'metric' }"
                  @click="ckptSortMode = 'metric'"
                >
                  按效果
                </button>
                <button
                  type="button"
                  class="segmented-item"
                  :class="{ active: ckptSortMode === 'step' }"
                  @click="ckptSortMode = 'step'"
                >
                  按步数
                </button>
              </div>
              <button
                v-if="prunableCount > 0"
                type="button"
                class="btn btn-sm btn-secondary"
                title="按验证损失保留最好的 3 个检查点，确认前会预览保留与删除清单"
                @click="openPruneModal"
              >
                <Trash2 :size="13" />
                <span>仅保留 Top 3</span>
              </button>
            </div>
          </div>
          <div v-if="!selectedAdapter.checkpoints?.length" class="empty-state compact-empty">
            <p class="empty-state-desc">当前目录下尚未检测到检查点文件。</p>
          </div>
          <div v-else class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>文件名</th>
                  <th>步数</th>
                  <th v-if="hasCheckpointMetrics" title="验证损失越低表示泛化效果越好">验证损失</th>
                  <th>体积</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="ckpt in sortedCheckpoints" :key="ckpt.filename">
                  <td>
                    <span class="font-mono ckpt-name">{{ ckpt.filename }}</span>
                    <span v-if="ckpt.is_final" class="badge badge-ok" style="margin-left: 6px">最终权重</span>
                    <span v-else-if="ckpt.rank === 1" class="badge badge-ok" style="margin-left: 6px">最佳 #1</span>
                    <span v-else-if="ckpt.rank === 2" class="badge badge-accent" style="margin-left: 6px">#2</span>
                    <span v-else-if="ckpt.rank === 3" class="badge badge-neutral" style="margin-left: 6px">#3</span>
                    <span
                      v-else-if="!ckpt.rank && ckpt.filename === selectedAdapter.best_checkpoint"
                      class="badge badge-accent"
                      style="margin-left: 6px"
                    >
                      推荐
                    </span>
                  </td>
                  <td class="tabular-nums">{{ ckpt.step > 0 ? ckpt.step : '最终' }}</td>
                  <td v-if="hasCheckpointMetrics" class="tabular-nums">
                    <template v-if="ckpt.val_loss != null">
                      <div class="ckpt-loss-val">{{ ckpt.val_loss.toFixed(4) }}</div>
                      <div v-if="ckpt.train_loss != null" class="ckpt-loss-sub">
                        训练 {{ ckpt.train_loss.toFixed(4) }}
                      </div>
                    </template>
                    <span v-else-if="ckpt.is_final" class="field-hint">—</span>
                    <span v-else class="field-hint" title="该步数没有对应的验证损失记录，清理时将默认保留">未评估</span>
                  </td>
                  <td class="tabular-nums">{{ formatBytes(ckpt.size_bytes) }}</td>
                  <td>
                    <div class="cell-actions">
                      <button
                        v-if="selectedAdapter.run_id"
                        type="button"
                        class="btn btn-sm btn-soft"
                        @click="workbench.openTrainWith({ baseModelId: selectedAdapter.base_model_id, parentRunId: selectedAdapter.run_id, parentCheckpoint: ckpt.filename })"
                      >
                        <GitFork :size="12" />
                        <span>继续训练</span>
                      </button>
                      <button
                        type="button"
                        class="btn btn-sm btn-secondary"
                        @click="openFuseModal(ckpt.filename)"
                      >
                        融合
                      </button>
                      <button
                        type="button"
                        class="btn btn-sm btn-secondary"
                        @click="workbench.openExportWith({ baseModelId: selectedAdapter.base_model_id, adapterId: selectedAdapter.id, checkpoint: ckpt.filename })"
                      >
                        导出
                      </button>
                      <button
                        type="button"
                        class="btn btn-sm btn-ghost danger-icon"
                        title="删除此检查点"
                        @click="deleteCkptTarget = { adapter: selectedAdapter, filename: ckpt.filename }"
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

        <!-- Base vs LoRA 同屏对比 -->
        <section class="panel">
          <div class="panel-header">
            <div class="header-with-icon">
              <Scale :size="15" />
              <div>
                <h3 class="section-title">基座 vs LoRA 同屏对比</h3>
                <p class="section-sub">
                  先运行基座、再加载 LoRA 顺序执行，避免双倍{{ envStore.isTorch ? '显存' : '统一内存' }}峰值
                </p>
              </div>
            </div>
            <button
              type="button"
              class="btn btn-sm btn-primary"
              :disabled="trainStore.comparing || !compareForm.base_model_id || !compareForm.prompt.trim()"
              @click="runCompare"
            >
              <Loader2 v-if="trainStore.comparing" :size="13" class="spin" />
              <Scale v-else :size="13" />
              <span>{{ trainStore.comparing ? '对比推理中…' : '开始同屏对比' }}</span>
            </button>
          </div>
          <div class="panel-body form-stack">
            <div v-if="trainStore.comparing" class="banner banner-info">
              <Loader2 :size="15" class="spin banner-icon" />
              <div class="banner-content">{{ compareStageText }}</div>
            </div>

            <div class="form-grid">
              <div class="form-field">
                <label class="field-label">基座模型</label>
                <select v-model="compareForm.base_model_id" class="select">
                  <option value="" disabled>请选择基座模型</option>
                  <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.id">
                    {{ m.repo_id }}
                  </option>
                </select>
              </div>
              <div class="form-field">
                <label class="field-label">对比检查点</label>
                <select v-model="compareForm.checkpoint" class="select">
                  <option value="">默认最终权重</option>
                  <option
                    v-for="ckpt in sortedCheckpoints"
                    :key="ckpt.filename"
                    :value="ckpt.filename"
                  >
                    {{ checkpointOptionLabel(ckpt) }}
                  </option>
                </select>
              </div>
              <div class="form-field">
                <label class="field-label">温度（temperature）</label>
                <input v-model.number="compareForm.temperature" type="number" min="0" max="2" step="0.1" class="input tabular-nums" />
              </div>
              <div class="form-field">
                <label class="field-label">最大输出 Tokens</label>
                <input v-model.number="compareForm.max_tokens" type="number" min="64" max="4096" step="64" class="input tabular-nums" />
              </div>
            </div>

            <div class="form-field">
              <label class="field-label">系统提示词（可选）</label>
              <input v-model="compareForm.system_prompt" type="text" class="input" placeholder="例如 你是一个简洁准确的中文技术助手。" />
            </div>

            <div class="form-field">
              <label class="field-label">测试问题</label>
              <textarea
                v-model="compareForm.prompt"
                class="textarea"
                rows="2"
                @input="comparePromptTouched = true"
              />
            </div>

            <div v-if="trainStore.compareResult" class="compare-grid">
              <div class="compare-col">
                <div class="compare-col-head">
                  <span class="badge badge-neutral">阶段 1/2 · 基座模型</span>
                  <div class="compare-stats tabular-nums">
                    <span>{{ formatDurationMs(trainStore.compareResult.base_duration_ms) }}</span>
                    <span>{{ trainStore.compareResult.base_tok_per_sec.toFixed(1) }} tok/s</span>
                    <button
                      type="button"
                      class="btn btn-sm btn-ghost"
                      @click="copyCompareOutput('base', trainStore.compareResult.base_text)"
                    >
                      <Check v-if="copiedSide === 'base'" :size="12" />
                      <Copy v-else :size="12" />
                    </button>
                  </div>
                </div>
                <details v-if="trainStore.compareResult.base_reasoning" class="think-block">
                  <summary>查看思考过程</summary>
                  <pre class="think-content">{{ trainStore.compareResult.base_reasoning }}</pre>
                </details>
                <div class="compare-text">{{ trainStore.compareResult.base_text || '（无输出内容）' }}</div>
              </div>

              <div class="compare-col lora">
                <div class="compare-col-head">
                  <span class="badge badge-accent">阶段 2/2 · LoRA 微调后</span>
                  <div class="compare-stats tabular-nums">
                    <span>{{ formatDurationMs(trainStore.compareResult.adapter_duration_ms) }}</span>
                    <span>{{ trainStore.compareResult.adapter_tok_per_sec.toFixed(1) }} tok/s</span>
                    <button
                      type="button"
                      class="btn btn-sm btn-ghost"
                      @click="copyCompareOutput('adapter', trainStore.compareResult.adapter_text)"
                    >
                      <Check v-if="copiedSide === 'adapter'" :size="12" />
                      <Copy v-else :size="12" />
                    </button>
                  </div>
                </div>
                <details v-if="trainStore.compareResult.adapter_reasoning" class="think-block">
                  <summary>查看思考过程</summary>
                  <pre class="think-content">{{ trainStore.compareResult.adapter_reasoning }}</pre>
                </details>
                <div class="compare-text">{{ trainStore.compareResult.adapter_text || '（无输出内容）' }}</div>
              </div>
            </div>
          </div>
        </section>

        <LogPanel
          v-if="isFusing || fuseLogs.length > 0"
          :logs="fuseLogs"
          title="融合模型实时日志"
          max-height="200px"
        />
      </div>
    </div>

    <!-- 导入外部 Adapter 弹窗 -->
    <div v-if="importOpen" class="modal-backdrop" @click.self="!importing && (importOpen = false)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">导入外部 LoRA Adapter</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="importOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">Adapter 目录</label>
            <div class="input-row">
              <input v-model="importForm.dir_path" type="text" class="input font-mono" placeholder="选择包含 adapter_config.json / safetensors 的目录" />
              <button type="button" class="btn btn-secondary" @click="pickImportDir">浏览</button>
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">显示名称</label>
            <input v-model="importForm.name" type="text" class="input" />
          </div>
          <div class="form-field">
            <label class="field-label">关联基座模型</label>
            <select v-model="importForm.base_model_id" class="select">
              <option value="">暂不绑定</option>
              <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">备注（可选）</label>
            <textarea v-model="importForm.notes" class="textarea" rows="2" />
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="importOpen = false">取消</button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="importing || !importForm.dir_path.trim() || !importForm.name.trim()"
            @click="submitImport"
          >
            确认导入
          </button>
        </div>
      </div>
    </div>

    <!-- 融合为独立模型弹窗 -->
    <div v-if="fuseOpen" class="modal-backdrop" @click.self="!fusing && (fuseOpen = false)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">{{ envStore.isTorch ? '融合为独立 HF 模型' : '融合为独立 MLX 模型' }}</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="fuseOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">基座模型</label>
            <select v-model="fuseForm.base_model_id" class="select">
              <option value="" disabled>请选择基座模型</option>
              <option v-for="m in modelsStore.localModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">检查点</label>
            <select v-model="fuseForm.checkpoint" class="select">
              <option value="">默认最终权重</option>
              <option
                v-for="ckpt in sortedCheckpoints"
                :key="ckpt.filename"
                :value="ckpt.filename"
              >
                {{ checkpointOptionLabel(ckpt) }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">新模型名称</label>
            <input v-model="fuseForm.output_name" type="text" class="input" />
          </div>
          <div class="form-field">
            <label class="field-label">输出目录（留空则使用默认产物目录）</label>
            <div class="input-row">
              <input v-model="fuseForm.output_dir" type="text" class="input font-mono" placeholder="默认自动创建" />
              <button type="button" class="btn btn-secondary" @click="pickFuseOutputDir">浏览</button>
            </div>
          </div>
          <label class="checkbox-label">
            <input v-model="fuseForm.dequantize" type="checkbox" />
            <span>反量化融合（输出全精度权重，体积与内存占用较大）</span>
          </label>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="fuseOpen = false">取消</button>
          <button
            type="button"
            class="btn btn-primary"
            :disabled="fusing || !fuseForm.base_model_id"
            @click="submitFuse"
          >
            <Loader2 v-if="fusing" :size="14" class="spin" />
            <span>开始融合</span>
          </button>
        </div>
      </div>
    </div>

    <!-- 删除 Adapter 确认 -->
    <div v-if="deleteAdapterTarget" class="modal-backdrop" @click.self="!deleting && (deleteAdapterTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除 LoRA Adapter</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteAdapterTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">确定删除 <strong>{{ deleteAdapterTarget.name }}</strong> 吗？</p>
          <label class="checkbox-label">
            <input v-model="deleteAdapterFiles" type="checkbox" />
            <span>同时删除本地 Adapter 权重文件（不可恢复）</span>
          </label>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteAdapterTarget = null">取消</button>
          <button type="button" class="btn btn-danger-solid" :disabled="deleting" @click="confirmDeleteAdapter">
            确认删除
          </button>
        </div>
      </div>
    </div>

    <!-- 删除检查点确认 -->
    <div v-if="deleteCkptTarget" class="modal-backdrop" @click.self="!deleting && (deleteCkptTarget = null)">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除检查点文件</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteCkptTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            确定删除检查点 <code>{{ deleteCkptTarget.filename }}</code> 吗？此操作将直接删除磁盘文件且不可恢复。
          </p>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteCkptTarget = null">取消</button>
          <button type="button" class="btn btn-danger-solid" :disabled="deleting" @click="confirmDeleteCheckpoint">
            确认删除
          </button>
        </div>
      </div>
    </div>

    <!-- 仅保留 Top 3 确认 -->
    <div v-if="pruneOpen" class="modal-backdrop" @click.self="!pruning && (pruneOpen = false)">
      <div class="modal-dialog prune-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">仅保留 Top 3 检查点</h3>
          <button type="button" class="btn btn-ghost btn-icon" :disabled="pruning" @click="pruneOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            将按验证损失保留排名前 3 的检查点，并自动保留没有验证损失的检查点。删除后磁盘文件不可恢复。
          </p>
          <label class="checkbox-label">
            <input v-model="pruneKeepFinal" type="checkbox" :disabled="pruning" />
            <span>保留最终权重 <code>{{ finalCheckpointName }}</code></span>
          </label>
          <div class="prune-section">
            <div class="prune-section-title">
              将保留（{{ prunePlan.toKeep.length }} 个）
            </div>
            <ul class="prune-list">
              <li v-for="ckpt in prunePlan.toKeep" :key="`keep-${ckpt.filename}`" class="prune-item keep">
                <span class="font-mono">{{ ckpt.filename }}</span>
                <span class="prune-item-meta tabular-nums">
                  <span v-if="ckpt.is_final" class="badge badge-ok">最终权重</span>
                  <span v-else-if="ckpt.rank === 1" class="badge badge-ok">最佳 #1</span>
                  <span v-else-if="ckpt.rank === 2" class="badge badge-accent">#2</span>
                  <span v-else-if="ckpt.rank === 3" class="badge badge-neutral">#3</span>
                  <span v-else class="badge badge-neutral">未评估</span>
                  <span v-if="ckpt.val_loss != null">{{ ckpt.val_loss.toFixed(4) }}</span>
                </span>
              </li>
            </ul>
          </div>
          <div class="prune-section">
            <div class="prune-section-title danger">
              将删除（{{ prunePlan.toDelete.length }} 个 · 预计释放 {{ formatBytes(prunePlan.freedBytes) }}）
            </div>
            <ul v-if="prunePlan.toDelete.length > 0" class="prune-list">
              <li v-for="ckpt in prunePlan.toDelete" :key="`del-${ckpt.filename}`" class="prune-item del">
                <span class="font-mono">{{ ckpt.filename }}</span>
                <span class="prune-item-meta tabular-nums">
                  <span v-if="ckpt.val_loss != null">val {{ ckpt.val_loss.toFixed(4) }} (#{{ ckpt.rank }})</span>
                  <span v-else-if="ckpt.is_final">最终权重</span>
                  <span>{{ formatBytes(ckpt.size_bytes) }}</span>
                </span>
              </li>
            </ul>
            <p v-else class="field-hint">当前没有需要删除的文件。</p>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" :disabled="pruning" @click="pruneOpen = false">取消</button>
          <button
            type="button"
            class="btn btn-danger-solid"
            :disabled="pruning || prunePlan.toDelete.length === 0"
            @click="confirmPruneTop3"
          >
            <Loader2 v-if="pruning" :size="14" class="spin" />
            <span>{{ pruning ? '清理中…' : `确认删除（释放 ${formatBytes(prunePlan.freedBytes)}）` }}</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.adapter-layout {
  display: grid;
  grid-template-columns: 260px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.adapter-list-panel {
  position: sticky;
  top: 0;
}

.adapter-list {
  display: flex;
  flex-direction: column;
  padding: 6px;
  gap: 3px;
  max-height: calc(100vh - 180px);
  overflow-y: auto;
}

.adapter-item {
  width: 100%;
  padding: 9px 10px;
  border: 1px solid transparent;
  border-radius: var(--radius-control);
  background: transparent;
  text-align: left;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.adapter-item:hover:not(.active) {
  background: var(--bg-surface);
}

.adapter-item.active {
  background: var(--accent-soft);
  border-color: #c5dbf8;
}

.adapter-item-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.adapter-item-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.adapter-item-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
  color: var(--text-secondary);
}

.adapter-detail {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.meta-readonly {
  height: 32px;
  display: flex;
  align-items: center;
  padding: 0 10px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  font-size: 12.5px;
  color: var(--text-secondary);
}

.meta-save-row {
  display: flex;
  justify-content: flex-end;
}

.compact-empty {
  padding: 20px;
}

.ckpt-name {
  font-size: 12px;
  color: var(--text-primary);
}

.ckpt-header-meta {
  display: flex;
  align-items: baseline;
  gap: 8px;
}

.ckpt-loss-val {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-primary);
}

.ckpt-loss-sub {
  font-size: 11px;
  color: var(--text-secondary);
}

.prune-dialog {
  width: min(560px, calc(100vw - 32px));
}

.prune-section {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.prune-section-title {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
}

.prune-section-title.danger {
  color: var(--status-err);
}

.prune-list {
  margin: 0;
  padding: 6px;
  list-style: none;
  border: 1px solid var(--border-default);
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 180px;
  overflow-y: auto;
}

.prune-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 5px 8px;
  border-radius: 5px;
  font-size: 12px;
}

.prune-item.keep {
  background: #f5f9f6;
}

.prune-item.del {
  background: var(--status-err-bg);
}

.prune-item-meta {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-secondary);
  white-space: nowrap;
}

.header-with-icon {
  display: flex;
  align-items: center;
  gap: 8px;
}

.compare-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.compare-col {
  border: 1px solid var(--border-default);
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.compare-col.lora {
  border-color: #c5dbf8;
  background: #f9fbff;
}

.compare-col-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  background: var(--bg-topbar);
  border-bottom: 1px solid var(--border-default);
}

.compare-stats {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: var(--text-secondary);
}

.think-block {
  margin: 8px 10px 0;
  padding: 6px 9px;
  border-radius: 5px;
  background: #eef2f7;
  font-size: 12px;
  color: var(--text-secondary);
}

.think-block summary {
  cursor: pointer;
  user-select: none;
}

.think-content {
  margin: 6px 0 0;
  font-family: var(--font-mono);
  font-size: 11.5px;
  white-space: pre-wrap;
  word-break: break-word;
}

.compare-text {
  padding: 11px 12px;
  font-size: 13px;
  line-height: 1.6;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--text-primary);
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.confirm-text {
  margin: 0;
  font-size: 13px;
}

@media (max-width: 980px) {
  .adapter-layout {
    grid-template-columns: 1fr;
  }
  .compare-grid {
    grid-template-columns: 1fr;
  }
}
</style>
