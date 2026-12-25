import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type ActiveTask,
  type CompareStagePayload,
  type DownloadProgressEventPayload,
  type LogLine,
  type TaskEventPayload,
  type TaskLogEventPayload,
  type TaskProgressPayload,
} from '@/lib/wails'

const MAX_LOG_LINES = 2000

export interface DownloadState {
  progress: number
  message: string
  updatedAt: number
}

export const useTasksStore = defineStore('tasks', () => {
  const activeTask = ref<ActiveTask | null>(null)
  const logsByTask = ref<Record<string, LogLine[]>>({})
  const downloadProgress = ref<Record<string, DownloadState>>({})
  const compareStage = ref('')
  const drawerOpen = ref(false)
  const selectedTaskId = ref('')
  const lastKBTaskId = ref('')
  const error = ref<FrontendError | null>(null)

  let unsubs: Array<() => void> = []
  let initialized = false

  const activeLogs = computed<LogLine[]>(() => {
    const targetId = selectedTaskId.value || activeTask.value?.id || ''
    if (!targetId) return []
    return logsByTask.value[targetId] ?? []
  })

  function clearError(): void {
    error.value = null
  }

  function appendLogLine(taskId: string, entry: LogLine): void {
    if (!taskId) return
    const current = logsByTask.value[taskId] ?? []
    const next = current.length >= MAX_LOG_LINES ? current.slice(current.length - MAX_LOG_LINES + 1) : current.slice()
    next.push(entry)
    logsByTask.value = {
      ...logsByTask.value,
      [taskId]: next,
    }
  }

  function handleTaskEvent(ev: TaskEventPayload): void {
    if (ev.type === 'task:started' && ev.payload && typeof ev.payload === 'object') {
      const started = ev.payload as ActiveTask
      if (isHeavyKind(ev.kind)) {
        activeTask.value = started
        if (!selectedTaskId.value) {
          selectedTaskId.value = started.id
        }
      } else if (
        ev.kind === 'env_install' &&
        typeof started.title === 'string' &&
        started.title.includes('知识库')
      ) {
        lastKBTaskId.value = ev.task_id || started.id || ''
      }
      return
    }
    if (ev.type === 'task:stopped') {
      if (activeTask.value && ev.task_id === activeTask.value.id) {
        activeTask.value = null
      }
      if (ev.kind === 'compare_eval') {
        compareStage.value = ''
      }
      return
    }
    if (ev.type === 'task:progress' && ev.payload && typeof ev.payload === 'object') {
      const prog = ev.payload as TaskProgressPayload
      if (activeTask.value && ev.task_id === activeTask.value.id) {
        activeTask.value = {
          ...activeTask.value,
          progress: prog.progress,
          message: prog.message,
        }
      }
      return
    }
    if (ev.type === 'compare:stage' && ev.payload && typeof ev.payload === 'object') {
      compareStage.value = (ev.payload as CompareStagePayload).stage || ''
    }
  }

  function isHeavyKind(kind: string): boolean {
    return (
      kind === 'train' ||
      kind === 'fuse' ||
      kind === 'export_gguf' ||
      kind === 'convert_mlx' ||
      kind === 'serve' ||
      kind === 'compare_eval'
    )
  }

  async function refreshActive(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      const active = await wailsApi.task.active()
      activeTask.value = active
      if (active && !selectedTaskId.value) {
        selectedTaskId.value = active.id
      }
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
    }
  }

  async function stopActive(): Promise<boolean> {
    clearError()
    try {
      await wailsApi.task.stopActive()
      await refreshActive()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    }
  }

  async function loadLogs(taskId: string): Promise<LogLine[]> {
    if (!taskId || !isWailsAvailable()) return []
    try {
      const lines = await wailsApi.task.logs(taskId)
      logsByTask.value = {
        ...logsByTask.value,
        [taskId]: lines,
      }
      return lines
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return []
    }
  }

  function toggleDrawer(open?: boolean): void {
    drawerOpen.value = typeof open === 'boolean' ? open : !drawerOpen.value
  }

  function selectTask(taskId: string): void {
    selectedTaskId.value = taskId
  }

  function clearTaskLogs(taskId: string): void {
    if (!taskId) return
    const copy = { ...logsByTask.value }
    delete copy[taskId]
    logsByTask.value = copy
  }

  async function init(): Promise<void> {
    if (!initialized) {
      initialized = true
      unsubs.push(
        onEvent<TaskEventPayload>(EVENTS.TASK_EVENT, handleTaskEvent),
        onEvent<TaskLogEventPayload>(EVENTS.TASK_LOG, (ev) => {
          appendLogLine(ev.task_id, ev.payload)
        }),
        onEvent<DownloadProgressEventPayload>(EVENTS.DOWNLOAD_PROGRESS, (ev) => {
          downloadProgress.value = {
            ...downloadProgress.value,
            [ev.task_id]: {
              progress: ev.payload.progress,
              message: ev.payload.message,
              updatedAt: Date.now(),
            },
          }
        }),
      )
    }
    await refreshActive()
  }

  function dispose(): void {
    for (const unsub of unsubs) {
      unsub()
    }
    unsubs = []
    initialized = false
  }

  return {
    activeTask,
    logsByTask,
    activeLogs,
    downloadProgress,
    compareStage,
    drawerOpen,
    selectedTaskId,
    lastKBTaskId,
    error,
    init,
    dispose,
    refreshActive,
    stopActive,
    loadLogs,
    toggleDrawer,
    selectTask,
    clearTaskLogs,
    clearError,
  }
})
