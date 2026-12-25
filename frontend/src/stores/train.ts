import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type AdapterRecord,
  type CompareRequest,
  type CompareResult,
  type CompareStagePayload,
  type ExportJobRecord,
  type ExportPlan,
  type ExportRequest,
  type FuseRequest,
  type MemoryEstimate,
  type MetricPoint,
  type PruneResult,
  type RunConfig,
  type TaskEventPayload,
  type TrainingRunRecord,
  type TrainMetricEventPayload,
} from '@/lib/wails'

export const useTrainStore = defineStore('train', () => {
  const runs = ref<TrainingRunRecord[]>([])
  const metricsByRun = ref<Record<string, MetricPoint[]>>({})
  const currentConfig = ref<RunConfig | null>(null)
  const memoryEstimate = ref<MemoryEstimate | null>(null)
  const activeRunId = ref('')
  const loadingRuns = ref(false)
  const starting = ref(false)

  const adapters = ref<AdapterRecord[]>([])
  const loadingAdapters = ref(false)
  const comparing = ref(false)
  const compareResult = ref<CompareResult | null>(null)
  const compareStage = ref('')

  const exportPlan = ref<ExportPlan | null>(null)
  const exportJobs = ref<ExportJobRecord[]>([])
  const loadingExports = ref(false)

  const error = ref<FrontendError | null>(null)

  let unsubs: Array<() => void> = []
  let initialized = false

  const activeMetrics = computed<MetricPoint[]>(() => {
    if (!activeRunId.value) return []
    return metricsByRun.value[activeRunId.value] ?? []
  })

  function clearError(): void {
    error.value = null
  }

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  // ---------- 训练 ----------

  async function recommendPreset(
    preset: 'conservative' | 'balanced' | 'quality' | string,
    baseModelId: string,
    datasetId: string,
  ): Promise<RunConfig | null> {
    clearError()
    try {
      const cfg = await wailsApi.train.recommendPreset(preset, baseModelId, datasetId)
      currentConfig.value = cfg
      memoryEstimate.value = await wailsApi.train.estimateMemory(cfg)
      return cfg
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function estimateMemory(cfg: RunConfig): Promise<MemoryEstimate | null> {
    clearError()
    try {
      const est = await wailsApi.train.estimateMemory(cfg)
      memoryEstimate.value = est
      return est
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function startTrain(cfg: RunConfig): Promise<string | null> {
    starting.value = true
    clearError()
    try {
      const runId = await wailsApi.train.start(cfg)
      activeRunId.value = runId
      metricsByRun.value = {
        ...metricsByRun.value,
        [runId]: [],
      }
      await loadRuns()
      return runId
    } catch (err) {
      setError(err)
      return null
    } finally {
      starting.value = false
    }
  }

  async function stopTrain(): Promise<boolean> {
    clearError()
    try {
      await wailsApi.train.stop()
      await loadRuns()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function loadRuns(): Promise<TrainingRunRecord[]> {
    if (!isWailsAvailable()) return []
    loadingRuns.value = true
    try {
      const list = await wailsApi.train.listRuns()
      runs.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingRuns.value = false
    }
  }

  async function loadMetrics(runId: string): Promise<MetricPoint[]> {
    if (!runId || !isWailsAvailable()) return []
    try {
      const pts = await wailsApi.train.getMetrics(runId)
      metricsByRun.value = {
        ...metricsByRun.value,
        [runId]: pts,
      }
      return pts
    } catch (err) {
      setError(err)
      return []
    }
  }

  async function deleteRun(runId: string, deleteFiles: boolean): Promise<boolean> {
    clearError()
    try {
      await wailsApi.train.deleteRun(runId, deleteFiles)
      const copy = { ...metricsByRun.value }
      delete copy[runId]
      metricsByRun.value = copy
      if (activeRunId.value === runId) {
        activeRunId.value = ''
      }
      await Promise.all([loadRuns(), loadAdapters()])
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  // ---------- Adapter 与对比 / 融合 ----------

  async function loadAdapters(): Promise<AdapterRecord[]> {
    if (!isWailsAvailable()) return []
    loadingAdapters.value = true
    try {
      const list = await wailsApi.adapter.list()
      adapters.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingAdapters.value = false
    }
  }

  async function importExternalAdapter(
    name: string,
    baseModelId: string,
    dirPath: string,
    notes: string,
  ): Promise<AdapterRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.adapter.importExternal(name, baseModelId, dirPath, notes)
      await loadAdapters()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function updateAdapterMeta(id: string, name: string, notes: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.adapter.updateMeta(id, name, notes)
      await loadAdapters()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function deleteAdapterCheckpoint(id: string, filename: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.adapter.deleteCheckpoint(id, filename)
      await loadAdapters()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function pruneCheckpointsKeepTop(
    id: string,
    keepTop = 3,
    keepFinal = true,
  ): Promise<PruneResult | null> {
    clearError()
    try {
      const res = await wailsApi.adapter.pruneCheckpointsKeepTop(id, keepTop, keepFinal)
      await loadAdapters()
      return res
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function deleteAdapter(id: string, deleteFiles: boolean): Promise<boolean> {
    clearError()
    try {
      await wailsApi.adapter.delete(id, deleteFiles)
      await loadAdapters()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function compareBaseVsLoRA(req: CompareRequest): Promise<CompareResult | null> {
    comparing.value = true
    compareResult.value = null
    compareStage.value = 'base'
    clearError()
    try {
      const res = await wailsApi.adapter.compareBaseVsLoRA(req)
      compareResult.value = res
      return res
    } catch (err) {
      setError(err)
      return null
    } finally {
      comparing.value = false
      compareStage.value = ''
    }
  }

  async function startFuse(req: FuseRequest): Promise<string | null> {
    clearError()
    try {
      return await wailsApi.adapter.startFuse(req)
    } catch (err) {
      setError(err)
      return null
    }
  }

  // ---------- GGUF 导出与 Ollama ----------

  async function previewExportPlan(req: ExportRequest): Promise<ExportPlan | null> {
    clearError()
    try {
      const plan = await wailsApi.export.previewPlan(req)
      exportPlan.value = plan
      return plan
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function startExport(req: ExportRequest): Promise<string | null> {
    clearError()
    try {
      const jobId = await wailsApi.export.start(req)
      await loadExportJobs()
      return jobId
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function writeModelfile(
    ggufPath: string,
    modelType: string,
    systemPrompt: string,
  ): Promise<string | null> {
    clearError()
    try {
      return await wailsApi.export.writeModelfile(ggufPath, modelType, systemPrompt)
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function importToOllama(modelName: string, modelfilePath: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.export.importToOllama(modelName, modelfilePath)
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function loadExportJobs(): Promise<ExportJobRecord[]> {
    if (!isWailsAvailable()) return []
    loadingExports.value = true
    try {
      const list = await wailsApi.export.listJobs()
      exportJobs.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingExports.value = false
    }
  }

  async function init(): Promise<void> {
    if (!initialized) {
      initialized = true
      unsubs.push(
        onEvent<TrainMetricEventPayload>(EVENTS.TRAIN_METRIC, (ev) => {
          const current = metricsByRun.value[ev.run_id] ?? []
          metricsByRun.value = {
            ...metricsByRun.value,
            [ev.run_id]: [...current, ev.point],
          }
          activeRunId.value = ev.run_id
        }),
        onEvent<TaskEventPayload>(EVENTS.TASK_EVENT, (ev) => {
          if (ev.type === 'compare:stage' && ev.payload && typeof ev.payload === 'object') {
            compareStage.value = (ev.payload as CompareStagePayload).stage || ''
          }
          if (ev.type === 'task:stopped') {
            if (ev.kind === 'train') {
              void Promise.all([loadRuns(), loadAdapters()])
            } else if (ev.kind === 'fuse' || ev.kind === 'export_gguf') {
              void loadExportJobs()
            } else if (ev.kind === 'compare_eval') {
              compareStage.value = ''
            }
          }
        }),
      )
    }
    if (isWailsAvailable()) {
      await Promise.all([loadRuns(), loadAdapters(), loadExportJobs()])
    }
  }

  function dispose(): void {
    for (const unsub of unsubs) {
      unsub()
    }
    unsubs = []
    initialized = false
  }

  return {
    runs,
    metricsByRun,
    activeMetrics,
    currentConfig,
    memoryEstimate,
    activeRunId,
    loadingRuns,
    starting,
    adapters,
    loadingAdapters,
    comparing,
    compareResult,
    compareStage,
    exportPlan,
    exportJobs,
    loadingExports,
    error,
    init,
    dispose,
    recommendPreset,
    estimateMemory,
    startTrain,
    stopTrain,
    loadRuns,
    loadMetrics,
    deleteRun,
    loadAdapters,
    importExternalAdapter,
    updateAdapterMeta,
    deleteAdapterCheckpoint,
    pruneCheckpointsKeepTop,
    deleteAdapter,
    compareBaseVsLoRA,
    startFuse,
    previewExportPlan,
    startExport,
    writeModelfile,
    importToOllama,
    loadExportJobs,
    clearError,
  }
})
