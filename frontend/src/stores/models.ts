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
  const searchResults = ref<HFModelItem[]>([])
  const downloads = ref<Record<string, DownloadTaskItem>>({})
  const loadingPresets = ref(false)
  const loadingLocal = ref(false)
  const searching = ref(false)
  const error = ref<FrontendError | null>(null)

  let unsubs: Array<() => void> = []
  let initialized = false

  const activeDownloads = computed(() =>
    Object.values(downloads.value).filter((item) => item.status === 'running'),
  )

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
    searching.value = true
    clearError()
    try {
      const list = await wailsApi.model.searchHF(query, limit)
      searchResults.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      searching.value = false
    }
  }

  async function startDownload(repoId: string): Promise<string | null> {
    clearError()
    try {
      const taskId = await wailsApi.model.startDownload(repoId)
      downloads.value = {
        ...downloads.value,
        [taskId]: {
          taskId,
          repoId,
          progress: 0,
          message: '正在准备下载...',
          status: 'running',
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
        onEvent<DownloadProgressEventPayload>(EVENTS.DOWNLOAD_PROGRESS, (ev) => {
          const prev = downloads.value[ev.task_id]
          const msg = ev.payload.message || ''
          const status = msg.includes('下载失败')
            ? 'failed'
            : msg.includes('下载已取消')
              ? 'canceled'
              : ev.payload.progress >= 1
                ? 'completed'
                : 'running'
          downloads.value = {
            ...downloads.value,
            [ev.task_id]: {
              taskId: ev.task_id,
              repoId: prev?.repoId ?? ev.task_id,
              progress: ev.payload.progress,
              message: msg,
              status,
            },
          }
        }),
        onEvent<TaskEventPayload>(EVENTS.TASK_EVENT, (ev) => {
          if (ev.type === 'task:stopped' && ev.kind === 'download') {
            if (ev.task_id && downloads.value[ev.task_id]?.status === 'running') {
              const prev = downloads.value[ev.task_id]
              downloads.value = {
                ...downloads.value,
                [ev.task_id]: {
                  ...prev,
                  status: prev.progress >= 1 ? 'completed' : 'failed',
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
    searchResults,
    downloads,
    activeDownloads,
    loadingPresets,
    loadingLocal,
    searching,
    error,
    init,
    dispose,
    loadPresets,
    scanAndList,
    searchHF,
    startDownload,
    cancelDownload,
    importLocal,
    deleteModel,
    startConvert,
    clearError,
  }
})
