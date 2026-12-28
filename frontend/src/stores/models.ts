import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type ConvertRequest,
  type DownloadProgressEventPayload,
  type HFModelItem,
  type ModelRecord,
  type PresetModel,
  type ScanSkippedItem,
  type TaskEventPayload,
} from '@/lib/wails'

export interface DownloadTaskItem {
  taskId: string
  repoId: string
  progress: number
  message: string
  status: 'running' | 'completed' | 'canceled' | 'failed'
}

export const useModelsStore = defineStore('models', () => {
  const presets = ref<PresetModel[]>([])
  const localModels = ref<ModelRecord[]>([])
  const skippedModels = ref<ScanSkippedItem[]>([])
  const searchResults = ref<HFModelItem[]>([])
  const searchPage = ref(1)
  const searchPageSize = ref(20)
  const searchHasMore = ref(false)
  const searchHasLoaded = ref(false)
  const lastSearchQuery = ref('')
  const lastSearchCategory = ref('text-generation')
  const lastMinParams = ref(0)
  const lastMaxParams = ref(0)
  const lastMinBytes = ref(0)
  const lastMaxBytes = ref(0)
  const lastOnlyUsable = ref(true)
  const downloads = ref<Record<string, DownloadTaskItem>>({})
  const loadingPresets = ref(false)
  const loadingLocal = ref(false)
  const searching = ref(false)
  const searchError = ref<FrontendError | null>(null)
  const error = ref<FrontendError | null>(null)

  let unsubs: Array<() => void> = []
  let initialized = false
  let searchSeq = 0

  const activeDownloads = computed(() =>
    Object.values(downloads.value).filter((item) => item.status === 'running'),
  )
  const hasFinishedDownloads = computed(() =>
    Object.values(downloads.value).some((item) => item.status !== 'running'),
  )
  const chatModels = computed(() =>
    localModels.value.filter(
      (m) => !m.capability || m.capability === 'llm' || m.capability === 'vlm',
    ),
  )
  const asrModels = computed(() => localModels.value.filter((m) => m.capability === 'asr'))
  const ttsModels = computed(() => localModels.value.filter((m) => m.capability === 'tts'))

  function clearError(): void {
    error.value = null
  }

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  async function loadPresets(): Promise<PresetModel[]> {
    if (!isWailsAvailable()) return []
    loadingPresets.value = true
    try {
      const list = await wailsApi.model.presets()
      presets.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingPresets.value = false
    }
  }

  async function scanAndList(): Promise<ModelRecord[]> {
    if (!isWailsAvailable()) return []
    loadingLocal.value = true
    clearError()
    try {
      const list = await wailsApi.model.scanAndList()
      localModels.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingLocal.value = false
    }
  }

  async function searchHF(query: string, limit = 20): Promise<HFModelItem[]> {
    return searchHFPage(query, 1, limit)
  }

  async function searchHFPage(query: string, page = 1, pageSize = 20): Promise<HFModelItem[]> {
    return searchHFPageFiltered(query, '', 0, 0, page, pageSize)
  }

  async function searchHFPageFiltered(
    query: string,
    category: string,
    minParams: number,
    maxParams: number,
    page = 1,
    pageSize = 20,
    minBytes = 0,
    maxBytes = 0,
    onlyUsable = false,
  ): Promise<HFModelItem[]> {
    const seq = ++searchSeq
    searching.value = true
    searchError.value = null
    clearError()
    try {
      const res = await wailsApi.model.searchHFFiltered({
        query,
        category,
        min_params: minParams,
        max_params: maxParams,
        min_bytes: minBytes,
        max_bytes: maxBytes,
        only_usable: onlyUsable,
        page,
        page_size: pageSize,
      })
      if (seq !== searchSeq) return []
      searchResults.value = res.items ?? []
      searchPage.value = res.page || page
      searchPageSize.value = res.page_size || pageSize
      searchHasMore.value = Boolean(res.has_more)
      lastSearchQuery.value = query.trim()
      lastSearchCategory.value = category
      lastMinParams.value = minParams
      lastMaxParams.value = maxParams
      lastMinBytes.value = minBytes
      lastMaxBytes.value = maxBytes
      lastOnlyUsable.value = onlyUsable
      searchHasLoaded.value = true
      return searchResults.value
    } catch (err) {
      if (seq !== searchSeq) return []
      const fe = new FrontendError(parseAppError(err))
      error.value = fe
      searchError.value = fe
      searchHasLoaded.value = true
      return []
    } finally {
      if (seq === searchSeq) {
        searching.value = false
      }
    }
  }

  async function startDownload(repoId: string): Promise<string | null> {
    clearError()
    try {
      const taskId = await wailsApi.model.startDownload(repoId)
      const prev = downloads.value[taskId]
      downloads.value = {
        ...downloads.value,
        [taskId]: {
          taskId,
          repoId,
          progress: prev?.progress ?? 0,
          message: prev?.message ?? '正在准备下载...',
          status: prev?.status ?? 'running',
        },
      }
      return taskId
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function cancelDownload(taskId: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.model.cancelDownload(taskId)
      const prev = downloads.value[taskId]
      if (prev) {
        downloads.value = {
          ...downloads.value,
          [taskId]: { ...prev, status: 'canceled', message: '下载已取消' },
        }
      }
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  function removeDownload(taskId: string): void {
    const prev = downloads.value[taskId]
    if (!prev || prev.status === 'running') return
    const next = { ...downloads.value }
    delete next[taskId]
    downloads.value = next
  }

  function clearFinishedDownloads(): void {
    const next: Record<string, DownloadTaskItem> = {}
    for (const [id, item] of Object.entries(downloads.value)) {
      if (item.status === 'running') {
        next[id] = item
      }
    }
    downloads.value = next
  }

  async function importLocal(dirPath: string, alias: string): Promise<ModelRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.model.importLocal(dirPath, alias)
      await scanAndList()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function deleteModel(modelId: string, deleteFiles: boolean): Promise<number | null> {
    clearError()
    try {
      const affectedAdapters = await wailsApi.model.delete(modelId, deleteFiles)
      await scanAndList()
      return affectedAdapters
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function startConvert(req: ConvertRequest): Promise<string | null> {
    clearError()
    try {
      return await wailsApi.model.startConvert(req)
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function init(): Promise<void> {
    if (!initialized) {
      initialized = true
      unsubs.push(
        onEvent<ScanSkippedItem[]>(EVENTS.MODEL_SCAN_SKIPPED, (items) => {
          skippedModels.value = Array.isArray(items) ? items : []
        }),
        onEvent<DownloadProgressEventPayload>(EVENTS.DOWNLOAD_PROGRESS, (ev) => {
          const prev = downloads.value[ev.task_id]
          const msg = ev.payload.message || ''
          const finishedOk =
            ev.payload.progress >= 1 &&
            (msg.includes('下载完成') || msg.includes('下载已完成'))
          const status = msg.includes('下载失败')
            ? 'failed'
            : msg.includes('下载已取消')
              ? 'canceled'
              : finishedOk
                ? 'completed'
                : 'running'
          const progress =
            status === 'running'
              ? Math.max(0, Math.min(0.99, ev.payload.progress))
              : ev.payload.progress
          downloads.value = {
            ...downloads.value,
            [ev.task_id]: {
              taskId: ev.task_id,
              repoId: prev?.repoId ?? ev.task_id,
              progress,
              message: msg,
              status,
            },
          }
        }),
        onEvent<TaskEventPayload>(EVENTS.TASK_EVENT, (ev) => {
          if (ev.type === 'task:started' && ev.kind === 'download' && ev.task_id) {
            const payload = ev.payload as { title?: string } | undefined
            const rawTitle = typeof payload?.title === 'string' ? payload.title.trim() : ''
            const parsedRepo = rawTitle.startsWith('下载模型 ')
              ? rawTitle.slice('下载模型 '.length).trim()
              : ''
            const prev = downloads.value[ev.task_id]
            if (parsedRepo && (!prev || prev.repoId === ev.task_id)) {
              downloads.value = {
                ...downloads.value,
                [ev.task_id]: {
                  taskId: ev.task_id,
                  repoId: parsedRepo,
                  progress: prev?.progress ?? 0,
                  message: prev?.message ?? '正在准备下载...',
                  status: prev?.status ?? 'running',
                },
              }
            }
            return
          }
          if (ev.type === 'task:stopped' && ev.kind === 'download') {
            if (ev.task_id && downloads.value[ev.task_id]?.status === 'running') {
              const prev = downloads.value[ev.task_id]
              const finishedOk =
                prev.progress >= 1 &&
                (prev.message.includes('下载完成') || prev.message.includes('下载已完成'))
              downloads.value = {
                ...downloads.value,
                [ev.task_id]: {
                  ...prev,
                  status: finishedOk ? 'completed' : 'failed',
                },
              }
            }
            void scanAndList()
          }
          if (ev.type === 'task:stopped' && (ev.kind === 'convert_mlx' || ev.kind === 'fuse')) {
            void scanAndList()
          }
        }),
      )
    }
    if (isWailsAvailable()) {
      await Promise.all([loadPresets(), scanAndList()])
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
    presets,
    localModels,
    chatModels,
    asrModels,
    ttsModels,
    skippedModels,
    searchResults,
    searchPage,
    searchPageSize,
    searchHasMore,
    searchHasLoaded,
    lastSearchQuery,
    lastSearchCategory,
    lastMinParams,
    lastMaxParams,
    lastMinBytes,
    lastMaxBytes,
    lastOnlyUsable,
    downloads,
    activeDownloads,
    hasFinishedDownloads,
    loadingPresets,
    loadingLocal,
    searching,
    searchError,
    error,
    init,
    dispose,
    loadPresets,
    scanAndList,
    searchHF,
    searchHFPage,
    searchHFPageFiltered,
    startDownload,
    cancelDownload,
    removeDownload,
    clearFinishedDownloads,
    importLocal,
    deleteModel,
    startConvert,
    clearError,
  }
})
