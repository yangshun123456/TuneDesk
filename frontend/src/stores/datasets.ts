import { defineStore } from 'pinia'
import { ref } from 'vue'
import {
  FrontendError,
  isWailsAvailable,
  parseAppError,
  wailsApi,
  type ChatTurn,
  type CleanCopyResult,
  type DatasetRecord,
  type OptimizeOptions,
  type OptimizeReport,
  type TemplatePreview,
  type TokenStats,
  type ValidationReport,
} from '@/lib/wails'

export interface ImportSingleDatasetParams {
  name: string
  srcPath: string
  trainPct: number
  validPct: number
  testPct: number
  seed: number
  skipInvalid: boolean
}

export interface MergePendingParams {
  datasetId: string
  newName: string
  trainPct: number
  validPct: number
  testPct: number
  seed: number
}

export const useDatasetsStore = defineStore('datasets', () => {
  const datasets = ref<DatasetRecord[]>([])
  const validationReport = ref<ValidationReport | null>(null)
  const tokenStatsByDataset = ref<Record<string, TokenStats>>({})
  const templatePreviews = ref<TemplatePreview[]>([])
  const loading = ref(false)
  const validating = ref(false)
  const analyzing = ref(false)
  const error = ref<FrontendError | null>(null)

  function clearError(): void {
    error.value = null
  }

  function clearValidation(): void {
    validationReport.value = null
  }

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  async function loadDatasets(): Promise<DatasetRecord[]> {
    if (!isWailsAvailable()) return []
    loading.value = true
    clearError()
    try {
      const list = await wailsApi.dataset.list()
      datasets.value = list
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loading.value = false
    }
  }

  async function validateFile(path: string): Promise<ValidationReport | null> {
    validating.value = true
    clearError()
    try {
      const report = await wailsApi.dataset.validateFile(path)
      validationReport.value = report
      return report
    } catch (err) {
      setError(err)
      return null
    } finally {
      validating.value = false
    }
  }

  async function importSingleFile(params: ImportSingleDatasetParams): Promise<DatasetRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.dataset.importSingleFile(
        params.name,
        params.srcPath,
        params.trainPct,
        params.validPct,
        params.testPct,
        params.seed,
        params.skipInvalid,
      )
      await loadDatasets()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function importDirectory(name: string, dirPath: string): Promise<DatasetRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.dataset.importDirectory(name, dirPath)
      await loadDatasets()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function exportCleanCopy(
    srcPath: string,
    destPath: string,
  ): Promise<CleanCopyResult | null> {
    clearError()
    try {
      return await wailsApi.dataset.exportCleanCopy(srcPath, destPath)
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function optimizeJSONL(
    srcPath: string,
    destPath: string,
    opts: OptimizeOptions,
  ): Promise<OptimizeReport | null> {
    clearError()
    try {
      return await wailsApi.dataset.optimizeJSONL(srcPath, destPath, opts)
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function appendPendingMessage(datasetId: string, messages: ChatTurn[]): Promise<boolean> {
    clearError()
    try {
      await wailsApi.dataset.appendPendingMessage(datasetId, messages)
      await loadDatasets()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function mergePending(params: MergePendingParams): Promise<DatasetRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.dataset.mergePending(
        params.datasetId,
        params.newName,
        params.trainPct,
        params.validPct,
        params.testPct,
        params.seed,
      )
      await loadDatasets()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function createMessages(
    name: string,
    initialMessages: ChatTurn[][],
  ): Promise<DatasetRecord | null> {
    clearError()
    try {
      const rec = await wailsApi.dataset.createMessages(name, initialMessages)
      await loadDatasets()
      return rec
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function computeTokenStats(
    datasetId: string,
    modelPath: string,
    maxSeq: number,
  ): Promise<TokenStats | null> {
    analyzing.value = true
    clearError()
    try {
      const stats = await wailsApi.dataset.tokenStats(datasetId, modelPath, maxSeq)
      tokenStatsByDataset.value = {
        ...tokenStatsByDataset.value,
        [datasetId]: stats,
      }
      await loadDatasets()
      return stats
    } catch (err) {
      setError(err)
      return null
    } finally {
      analyzing.value = false
    }
  }

  async function previewChatTemplate(
    datasetId: string,
    modelPath: string,
    limit = 5,
  ): Promise<TemplatePreview[]> {
    analyzing.value = true
    clearError()
    try {
      const items = await wailsApi.dataset.previewChatTemplate(datasetId, modelPath, limit)
      templatePreviews.value = items
      return items
    } catch (err) {
      setError(err)
      return []
    } finally {
      analyzing.value = false
    }
  }

  async function renameDataset(id: string, name: string): Promise<DatasetRecord | null> {
    clearError()
    try {
      const updated = await wailsApi.dataset.rename(id, name)
      await loadDatasets()
      return updated
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function deleteDataset(id: string, deleteFiles: boolean): Promise<boolean> {
    clearError()
    try {
      await wailsApi.dataset.delete(id, deleteFiles)
      await loadDatasets()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  return {
    datasets,
    validationReport,
    tokenStatsByDataset,
    templatePreviews,
    loading,
    validating,
    analyzing,
    error,
    loadDatasets,
    validateFile,
    importSingleFile,
    importDirectory,
    exportCleanCopy,
    optimizeJSONL,
    appendPendingMessage,
    mergePending,
    createMessages,
    computeTokenStats,
    previewChatTemplate,
    renameDataset,
    deleteDataset,
    clearValidation,
    clearError,
  }
})
