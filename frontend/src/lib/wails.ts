import * as WailsApp from '../../wailsjs/go/main/App'
import * as WailsRuntime from '../../wailsjs/runtime/runtime'
import type {
  adapter,
  config,
  dataset,
  env,
  kb,
  main,
  media,
  model,
  server,
  sysmon,
  task,
  train,
} from '../../wailsjs/go/models'

// 导出的前后端事件名称常量，与 app.go 严格对齐。
export const EVENTS = {
  SYS_STATS: 'sys:stats',
  TASK_EVENT: 'task:event',
  TASK_LOG: 'task:log',
  DOWNLOAD_PROGRESS: 'download:progress',
  MODEL_SCAN_SKIPPED: 'models:scan_skipped',
  TRAIN_METRIC: 'train:metric',
  SERVER_STATUS: 'server:status',
  CHAT_DELTA: 'chat:delta',
  CHAT_DONE: 'chat:done',
  CHAT_ERROR: 'chat:error',
  MEDIA_ASR_EVENT: 'media:asr_event',
} as const

export type EventName = (typeof EVENTS)[keyof typeof EVENTS]

// 互斥冲突时携带的活跃任务快照（与后端 task.ActiveTask 字段对齐）。
export interface ActiveTaskInfo {
  id: string
  kind: string
  title: string
  started_at?: string | number
  progress: number
  message: string
}

// 结构化双层错误：中文操作建议 + 可折叠原始技术详情 + 可选重任务冲突上下文。
export interface AppErrorPayload {
  code: string
  user_message: string
  raw_detail: string
  active_task?: ActiveTaskInfo
}

function asActiveTaskInfo(value: unknown): ActiveTaskInfo | undefined {
  if (typeof value !== 'object' || value === null) return undefined
  const record = value as Record<string, unknown>
  if (typeof record.id !== 'string' || typeof record.kind !== 'string') return undefined
  return {
    id: record.id,
    kind: record.kind,
    title: typeof record.title === 'string' ? record.title : '',
    started_at:
      typeof record.started_at === 'string' || typeof record.started_at === 'number'
        ? record.started_at
        : undefined,
    progress: typeof record.progress === 'number' ? record.progress : 0,
    message: typeof record.message === 'string' ? record.message : '',
  }
}

export class FrontendError extends Error {
  code: string
  userMessage: string
  rawDetail: string
  active_task?: ActiveTaskInfo

  constructor(payload: AppErrorPayload) {
    super(payload.user_message || payload.raw_detail || '操作失败')
    this.name = 'FrontendError'
    this.code = payload.code || 'unknown'
    this.userMessage = payload.user_message || this.message
    this.rawDetail = payload.raw_detail || ''
    if (payload.active_task) {
      this.active_task = payload.active_task
    }
  }
}

export function parseAppError(err: unknown): AppErrorPayload {
  if (err instanceof FrontendError) {
    return {
      code: err.code,
      user_message: err.userMessage,
      raw_detail: err.rawDetail,
      ...(err.active_task ? { active_task: err.active_task } : {}),
    }
  }
  if (typeof err === 'object' && err !== null) {
    const record = err as Record<string, unknown>
    if (typeof record.user_message === 'string' && record.user_message.length > 0) {
      const activeTask = asActiveTaskInfo(record.active_task)
      return {
        code: typeof record.code === 'string' ? record.code : 'unknown',
        user_message: record.user_message,
        raw_detail: typeof record.raw_detail === 'string' ? record.raw_detail : '',
        ...(activeTask ? { active_task: activeTask } : {}),
      }
    }
  }
  const raw = err instanceof Error ? err.message : typeof err === 'string' ? err : String(err ?? '')
  const trimmed = raw.trim()
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>
      if (typeof parsed.user_message === 'string' && parsed.user_message.length > 0) {
        const activeTask = asActiveTaskInfo(parsed.active_task)
        return {
          code: typeof parsed.code === 'string' ? parsed.code : 'unknown',
          user_message: parsed.user_message,
          raw_detail: typeof parsed.raw_detail === 'string' ? parsed.raw_detail : trimmed,
          ...(activeTask ? { active_task: activeTask } : {}),
        }
      }
    } catch {
      // 非 JSON 错误文本，按普通中文或原始错误消息兜底。
    }
  }
  return {
    code: 'unknown',
    user_message: trimmed || '操作失败，请重试或导出诊断包排查。',
    raw_detail: trimmed,
  }
}

export function parseTaskConflict(err: unknown): ActiveTaskInfo | null {
  const parsed = parseAppError(err)
  if (parsed.code !== 'task_conflict' || !parsed.active_task) {
    return null
  }
  return parsed.active_task
}

declare global {
  interface Window {
    go?: {
      main?: {
        App?: Record<string, unknown>
      }
    }
    runtime?: Record<string, unknown>
  }
}

export function isWailsAvailable(): boolean {
  return typeof window !== 'undefined' && Boolean(window.go?.main?.App)
}

export function isWailsRuntimeAvailable(): boolean {
  return typeof window !== 'undefined' && Boolean(window.runtime)
}

function wailsUnavailableError(): FrontendError {
  return new FrontendError({
    code: 'wails_unavailable',
    user_message: '当前不在 Wails 桌面客户端环境中，无法调用本地后端功能。',
    raw_detail: 'window.go.main.App is undefined',
  })
}

async function call<T>(invoker: () => Promise<T>): Promise<T> {
  if (!isWailsAvailable()) {
    throw wailsUnavailableError()
  }
  try {
    return await invoker()
  } catch (err) {
    throw new FrontendError(parseAppError(err))
  }
}

export function onEvent<T>(eventName: EventName, handler: (payload: T) => void): () => void {
  if (!isWailsRuntimeAvailable()) {
    return () => {}
  }
  return WailsRuntime.EventsOn(eventName, (payload: T) => {
    handler(payload)
  })
}

export function offEvent(eventName: EventName): void {
  if (!isWailsRuntimeAvailable()) {
    return
  }
  WailsRuntime.EventsOff(eventName)
}

export function onFileDrop(
  callback: (x: number, y: number, paths: string[]) => void,
  useDropTarget = true,
): void {
  if (!isWailsRuntimeAvailable()) {
    return
  }
  WailsRuntime.OnFileDrop(callback, useDropTarget)
}

export function offFileDrop(): void {
  if (!isWailsRuntimeAvailable()) {
    return
  }
  WailsRuntime.OnFileDropOff()
}

export function toggleWindowMaximise(): void {
  if (!isWailsRuntimeAvailable()) {
    return
  }
  WailsRuntime.WindowToggleMaximise()
}

export async function isWindowMaximised(): Promise<boolean> {
  if (!isWailsRuntimeAvailable()) {
    return false
  }
  return WailsRuntime.WindowIsMaximised()
}

// 强类型 DTO 重导出（使用纯类型避免调用方手动 new Wails 生成类）。
export type Settings = config.Settings
export type TokenStatus = main.TokenStatus
export type CleanCopyResult = main.CleanCopyResult
export type SysSnapshot = sysmon.Snapshot
export type EnvStatus = env.Status
export type CacheItem = env.CacheItem
export type CacheScanReport = env.CacheScanReport
export type CacheCleanupResult = env.CacheCleanupResult
export type GPUInfo = env.GPUInfo
export type BackendCapabilities = env.BackendCapabilities
export type ActiveTask = task.ActiveTask
export type LogLine = task.LogLine
export type PresetModel = model.PresetModel
export type HFModelItem = model.HFModelItem
export type HFSearchOptions = model.HFSearchOptions
export type HFSearchPage = model.HFSearchPage
export type ModelRecord = model.ModelRecord
export type ConvertRequest = model.ConvertRequest
export type ChatTurn = dataset.ChatTurn
export type LineError = dataset.LineError
export type ValidationReport = dataset.ValidationReport
export type OptimizeOptions = dataset.OptimizeOptions
export type OptimizeReport = dataset.OptimizeReport
export type DatasetRecord = dataset.DatasetRecord
export type TokenStats = dataset.TokenStats
export type TemplatePreview = dataset.TemplatePreview
export type RunConfig = train.RunConfig
export type MemoryEstimate = train.MemoryEstimate
export type MetricPoint = train.MetricPoint
export type TrainingRunRecord = train.TrainingRunRecord
export type CheckpointInfo = adapter.CheckpointInfo
export type PruneResult = adapter.PruneResult
export type AdapterRecord = adapter.AdapterRecord
export type CompareRequest = adapter.CompareRequest
export type CompareResult = adapter.CompareResult
export type FuseRequest = adapter.FuseRequest
export type ExportRequest = main.ExportRequestDTO
export type ExportPlan = main.ExportPlanDTO
export type ExportJobRecord = main.ExportJobRecordDTO
export type ServerConfig = server.ServerConfig
export type ServerStatus = server.Status
export type CodeSnippets = server.CodeSnippets
export type ChatSession = server.ChatSession
export type ChatAttachment = server.ChatAttachment
export type ChatMessage = Omit<server.ChatMessage, 'convertValues'>
export type ChatRequest = server.ChatRequest
export type ASRRequest = media.ASRRequest
export type ASRStreamRequest = media.ASRStreamRequest
export type ASRSegment = media.ASRSegment
export type ASRResult = media.ASRResult
export type TTSRequest = media.TTSRequest
export type TTSResult = media.TTSResult
export type KBBase = kb.KBBase
export type KBDocument = kb.KBDocument
export type Citation = kb.Citation
export type SearchResult = Omit<kb.SearchResult, 'convertValues'>
export type BackfillResult = kb.BackfillResult
export type ImportDocResult = Omit<kb.ImportDocResult, 'convertValues'>

// 事件负载类型定义。
export interface TaskProgressPayload {
  progress: number
  message: string
}

export interface CompareStagePayload {
  stage: 'base' | 'adapter' | string
}

export interface TaskEventPayload {
  type: 'task:started' | 'task:stopped' | 'task:progress' | 'compare:stage' | string
  task_id?: string
  kind: string
  payload?: ActiveTask | TaskProgressPayload | CompareStagePayload | unknown
}

export interface TaskLogEventPayload {
  type: 'task:log'
  task_id: string
  kind: string
  payload: LogLine
}

export interface DownloadProgressEventPayload {
  type: 'task:progress'
  task_id: string
  kind: 'download'
  payload: TaskProgressPayload
}

export interface ScanSkippedItem {
  repo_id: string
  path: string
  reason: string
}

export interface TrainMetricEventPayload {
  run_id: string
  point: MetricPoint
}

export interface ChatDeltaPayload {
  session_id: string
  reasoning_delta: string
  content_delta: string
  reasoning: string
  content: string
}

export interface ChatErrorPayload {
  session_id: string
  code: string
  user_message: string
  raw_detail: string
}

export interface ASREventPayload {
  event: 'ready' | 'progress' | 'warning' | 'partial' | 'segment' | 'done' | 'error' | string
  message?: string
  start?: number
  end?: number
  text?: string
  language?: string
  device_used?: string
  is_final?: boolean
  has_timestamps?: boolean
}

// 分组强类型 RPC 客户端。
export const wailsApi = {
  appVersion: (): Promise<string> => call(() => WailsApp.AppVersion()),
  initError: (): Promise<string> => call(() => WailsApp.InitError()),

  sys: {
    snapshot: (): Promise<SysSnapshot> => call(() => WailsApp.SysSnapshot()),
  },

  env: {
    detect: (): Promise<EnvStatus> => call(() => WailsApp.EnvDetect()),
    installRuntime: (pypiMirror: string, upgrade: boolean): Promise<void> =>
      call(() => WailsApp.EnvInstallRuntime(pypiMirror, upgrade)),
    installMLX: (pypiMirror: string, upgrade: boolean): Promise<void> =>
      call(() => WailsApp.EnvInstallMLX(pypiMirror, upgrade)),
    downloadGGUFScript: (): Promise<string> => call(() => WailsApp.EnvDownloadGGUFScript()),
    installGGUF: (pypiMirror: string, convertScriptPath: string): Promise<void> =>
      call(() => WailsApp.EnvInstallGGUF(pypiMirror, convertScriptPath)),
    installKB: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallKB(pypiMirror)),
    downloadKBModel: (): Promise<void> => call(() => WailsApp.EnvDownloadKBModel()),
    installASR: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallASR(pypiMirror)),
    installVLM: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallVLM(pypiMirror)),
    installMLXAudio: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallMLXAudio(pypiMirror)),
    installQwenAudio: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallQwenAudio(pypiMirror)),
    installTorchPillow: (pypiMirror: string): Promise<void> =>
      call(() => WailsApp.EnvInstallTorchPillow(pypiMirror)),
    exportDiagnostics: (destPath: string): Promise<void> =>
      call(() => WailsApp.EnvExportDiagnostics(destPath)),
    scanCache: (): Promise<CacheScanReport> =>
      call(() => WailsApp.EnvScanCache()),
    cleanCache: (ids: string[] = []): Promise<CacheCleanupResult> =>
      call(() => WailsApp.EnvCleanCache(ids)),
  },

  settings: {
    get: (): Promise<Settings> => call(() => WailsApp.SettingsGet()),
    save: (settings: Settings): Promise<void> => call(() => WailsApp.SettingsSave(settings)),
    getHFTokenStatus: (): Promise<TokenStatus> => call(() => WailsApp.SettingsGetHFTokenStatus()),
    setHFToken: (token: string): Promise<void> => call(() => WailsApp.SettingsSetHFToken(token)),
    deleteHFToken: (): Promise<void> => call(() => WailsApp.SettingsDeleteHFToken()),
  },

  dialog: {
    selectDirectory: (title: string): Promise<string> => call(() => WailsApp.SelectDirectory(title)),
    selectFile: (title: string, patterns: string[] = []): Promise<string> =>
      call(() => WailsApp.SelectFile(title, patterns)),
    selectFiles: (title: string, patterns: string[] = []): Promise<string[]> =>
      call(() => WailsApp.SelectFiles(title, patterns)),
    pickGGUFFile: (): Promise<string> => call(() => WailsApp.DialogPickGGUFFile()),
    pickAudioFile: (): Promise<string> => call(() => WailsApp.DialogPickAudioFile()),
    pickImageFiles: (): Promise<string[]> => call(() => WailsApp.DialogPickImageFiles()),
    saveFile: (title: string, defaultFilename: string, patterns: string[] = []): Promise<string> =>
      call(() => WailsApp.SaveFile(title, defaultFilename, patterns)),
  },

  revealInFinder: (path: string): Promise<void> => call(() => WailsApp.RevealInFinder(path)),

  task: {
    active: (): Promise<ActiveTask | null> => call(() => WailsApp.TaskActive()),
    stopActive: (): Promise<void> => call(() => WailsApp.TaskStopActive()),
    logs: (taskId: string): Promise<LogLine[]> => call(() => WailsApp.TaskLogs(taskId)),
  },

  model: {
    presets: (): Promise<PresetModel[]> => call(() => WailsApp.ModelPresets()),
    searchHF: (query: string, limit = 20): Promise<HFModelItem[]> =>
      call(() => WailsApp.ModelSearchHF(query, limit)),
    searchHFPage: (query: string, page = 1, pageSize = 20): Promise<HFSearchPage> =>
      call(() => WailsApp.ModelSearchHFPage(query, page, pageSize)),
    searchHFFiltered: (opts: HFSearchOptions): Promise<HFSearchPage> =>
      call(() => WailsApp.ModelSearchHFFiltered(opts)),
    startDownload: (repoId: string): Promise<string> =>
      call(() => WailsApp.ModelStartDownload(repoId)),
    cancelDownload: (taskId: string): Promise<void> =>
      call(() => WailsApp.ModelCancelDownload(taskId)),
    scanAndList: (): Promise<ModelRecord[]> => call(() => WailsApp.ModelScanAndList()),
    importLocal: (dirPath: string, alias: string): Promise<ModelRecord> =>
      call(() => WailsApp.ModelImportLocal(dirPath, alias)),
    delete: (modelId: string, deleteFiles: boolean): Promise<number> =>
      call(() => WailsApp.ModelDelete(modelId, deleteFiles)),
    startConvert: (req: ConvertRequest): Promise<string> =>
      call(() => WailsApp.ModelStartConvert(req)),
  },

  dataset: {
    list: (): Promise<DatasetRecord[]> => call(() => WailsApp.DatasetList()),
    validateFile: (path: string): Promise<ValidationReport> =>
      call(() => WailsApp.DatasetValidateFile(path)),
    importSingleFile: (
      name: string,
      srcPath: string,
      trainPct: number,
      validPct: number,
      testPct: number,
      seed: number,
      skipInvalid: boolean,
    ): Promise<DatasetRecord> =>
      call(() =>
        WailsApp.DatasetImportSingleFile(
          name,
          srcPath,
          trainPct,
          validPct,
          testPct,
          seed,
          skipInvalid,
        ),
      ),
    importDirectory: (name: string, dirPath: string): Promise<DatasetRecord> =>
      call(() => WailsApp.DatasetImportDirectory(name, dirPath)),
    exportCleanCopy: (srcPath: string, destPath: string): Promise<CleanCopyResult> =>
      call(() => WailsApp.DatasetExportCleanCopy(srcPath, destPath)),
    optimizeJSONL: (
      srcPath: string,
      destPath: string,
      opts: OptimizeOptions,
    ): Promise<OptimizeReport> =>
      call(() => WailsApp.DatasetOptimizeJSONL(srcPath, destPath, opts)),
    appendPendingMessage: (datasetId: string, messages: ChatTurn[]): Promise<void> =>
      call(() => WailsApp.DatasetAppendPendingMessage(datasetId, messages)),
    mergePending: (
      datasetId: string,
      newName: string,
      trainPct: number,
      validPct: number,
      testPct: number,
      seed: number,
    ): Promise<DatasetRecord> =>
      call(() =>
        WailsApp.DatasetMergePending(datasetId, newName, trainPct, validPct, testPct, seed),
      ),
    createMessages: (name: string, initialMessages: ChatTurn[][]): Promise<DatasetRecord> =>
      call(() => WailsApp.DatasetCreateMessages(name, initialMessages)),
    tokenStats: (datasetId: string, modelPath: string, maxSeq: number): Promise<TokenStats> =>
      call(() => WailsApp.DatasetTokenStats(datasetId, modelPath, maxSeq)),
    previewChatTemplate: (
      datasetId: string,
      modelPath: string,
      limit = 5,
    ): Promise<TemplatePreview[]> =>
      call(() => WailsApp.DatasetPreviewChatTemplate(datasetId, modelPath, limit)),
    rename: (id: string, name: string): Promise<DatasetRecord> =>
      call(() => WailsApp.DatasetRename(id, name)),
    delete: (id: string, deleteFiles: boolean): Promise<void> =>
      call(() => WailsApp.DatasetDelete(id, deleteFiles)),
  },

  train: {
    recommendPreset: (preset: string, baseModelId: string, datasetId: string): Promise<RunConfig> =>
      call(() => WailsApp.TrainRecommendPreset(preset, baseModelId, datasetId)),
    estimateMemory: (cfg: RunConfig): Promise<MemoryEstimate> =>
      call(() => WailsApp.TrainEstimateMemory(cfg)),
    start: (cfg: RunConfig): Promise<string> => call(() => WailsApp.TrainStart(cfg)),
    stop: (): Promise<void> => call(() => WailsApp.TrainStop()),
    listRuns: (): Promise<TrainingRunRecord[]> => call(() => WailsApp.TrainListRuns()),
    getMetrics: (runId: string): Promise<MetricPoint[]> =>
      call(() => WailsApp.TrainGetMetrics(runId)),
    deleteRun: (runId: string, deleteFiles: boolean): Promise<void> =>
      call(() => WailsApp.TrainDeleteRun(runId, deleteFiles)),
  },

  adapter: {
    list: (): Promise<AdapterRecord[]> => call(() => WailsApp.AdapterList()),
    importExternal: (
      name: string,
      baseModelId: string,
      dirPath: string,
      notes: string,
    ): Promise<AdapterRecord> =>
      call(() => WailsApp.AdapterImportExternal(name, baseModelId, dirPath, notes)),
    updateMeta: (id: string, name: string, notes: string): Promise<void> =>
      call(() => WailsApp.AdapterUpdateMeta(id, name, notes)),
    deleteCheckpoint: (id: string, filename: string): Promise<void> =>
      call(() => WailsApp.AdapterDeleteCheckpoint(id, filename)),
    pruneCheckpointsKeepTop: (
      id: string,
      keepTop: number,
      keepFinal: boolean,
    ): Promise<PruneResult> =>
      call(() => WailsApp.AdapterPruneCheckpointsKeepTop(id, keepTop, keepFinal)),
    delete: (id: string, deleteFiles: boolean): Promise<void> =>
      call(() => WailsApp.AdapterDelete(id, deleteFiles)),
    compareBaseVsLoRA: (req: CompareRequest): Promise<CompareResult> =>
      call(() => WailsApp.AdapterCompareBaseVsLoRA(req)),
    startFuse: (req: FuseRequest): Promise<string> => call(() => WailsApp.AdapterStartFuse(req)),
  },

  export: {
    previewPlan: (req: ExportRequest): Promise<ExportPlan> =>
      call(() => WailsApp.ExportPreviewPlan(req)),
    start: (req: ExportRequest): Promise<string> => call(() => WailsApp.ExportStart(req)),
    writeModelfile: (ggufPath: string, modelType: string, systemPrompt: string): Promise<string> =>
      call(() => WailsApp.ExportWriteModelfile(ggufPath, modelType, systemPrompt)),
    importToOllama: (modelName: string, modelfilePath: string): Promise<void> =>
      call(() => WailsApp.ExportImportToOllama(modelName, modelfilePath)),
    listJobs: (): Promise<ExportJobRecord[]> => call(() => WailsApp.ExportListJobs()),
  },

  kb: {
    createBase: (
      name: string,
      description: string,
      chunkSize = 0,
      chunkOverlap = 0,
    ): Promise<KBBase> =>
      call(() => WailsApp.KBCreateBase(name, description, chunkSize, chunkOverlap)),
    listBases: (): Promise<KBBase[]> => call(() => WailsApp.KBListBases()),
    renameBase: (id: string, name: string, description: string): Promise<KBBase> =>
      call(() => WailsApp.KBRenameBase(id, name, description)),
    deleteBase: (id: string): Promise<void> => call(() => WailsApp.KBDeleteBase(id)),
    importDocuments: (kbId: string, filePaths: string[]): Promise<ImportDocResult> =>
      call(() => WailsApp.KBImportDocuments(kbId, filePaths)),
    listDocuments: (kbId: string): Promise<KBDocument[]> =>
      call(() => WailsApp.KBListDocuments(kbId)),
    deleteDocument: (docId: string): Promise<void> => call(() => WailsApp.KBDeleteDocument(docId)),
    backfillEmbeddings: (kbId: string): Promise<BackfillResult> =>
      call(() => WailsApp.KBBackfillEmbeddings(kbId)),
    search: (kbId: string, query: string, topK = 4): Promise<SearchResult> =>
      call(() => WailsApp.KBSearch(kbId, query, topK)),
  },

  server: {
    start: (cfg: ServerConfig): Promise<void> => call(() => WailsApp.ServerStart(cfg)),
    stop: (): Promise<void> => call(() => WailsApp.ServerStop()),
    status: (): Promise<ServerStatus> => call(() => WailsApp.ServerStatus()),
    snippets: (): Promise<CodeSnippets> => call(() => WailsApp.ServerSnippets()),
  },

  chat: {
    listSessions: (): Promise<ChatSession[]> => call(() => WailsApp.ChatListSessions()),
    createSession: (
      title: string,
      systemPrompt: string,
      modelLabel: string,
    ): Promise<ChatSession> => call(() => WailsApp.ChatCreateSession(title, systemPrompt, modelLabel)),
    renameSession: (id: string, title: string): Promise<void> =>
      call(() => WailsApp.ChatRenameSession(id, title)),
    deleteSession: (id: string): Promise<void> => call(() => WailsApp.ChatDeleteSession(id)),
    listMessages: (sessionId: string): Promise<ChatMessage[]> =>
      call(() => WailsApp.ChatListMessages(sessionId)),
    clearSession: (sessionId: string): Promise<void> =>
      call(() => WailsApp.ChatClearSession(sessionId)),
    sendStream: (req: ChatRequest): Promise<ChatMessage> =>
      call(() => WailsApp.ChatSendStream(req)),
    readImageDataURL: (fileName: string): Promise<string> =>
      call(() => WailsApp.ChatReadImageDataURL(fileName)),
    stop: (): Promise<void> => call(() => WailsApp.ChatStop()),
  },

  media: {
    transcribe: (req: ASRRequest): Promise<ASRResult> =>
      call(() => WailsApp.ASRTranscribe(req)),
    stopASR: (): Promise<void> => call(() => WailsApp.ASRStop()),
    startASRStream: (req: ASRStreamRequest): Promise<void> =>
      call(() => WailsApp.ASRStartStream(req)),
    pushASRChunk: (pcmBase64: string): Promise<void> =>
      call(() => WailsApp.ASRPushAudioChunk(pcmBase64)),
    stopASRStream: (): Promise<ASRResult> =>
      call(() => WailsApp.ASRStopStream()),
    synthesize: (req: TTSRequest): Promise<TTSResult> =>
      call(() => WailsApp.TTSSynthesize(req)),
    stopTTS: (): Promise<void> => call(() => WailsApp.TTSStop()),
    saveAudio: (srcPath: string, destPath: string): Promise<void> =>
      call(() => WailsApp.TTSSaveAudio(srcPath, destPath)),
    saveText: (destPath: string, content: string): Promise<void> =>
      call(() => WailsApp.ASRSaveText(destPath, content)),
  },
}
