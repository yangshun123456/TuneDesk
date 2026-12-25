import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { FrontendError, isWailsAvailable, parseAppError, wailsApi, type EnvStatus } from '@/lib/wails'

export const useEnvStore = defineStore('env', () => {
  const status = ref<EnvStatus | null>(null)
  const detecting = ref(false)
  const installingMLX = ref(false)
  const installingGGUF = ref(false)
  const installingKB = ref(false)
  const downloadingKBModel = ref(false)
  const exportingDiagnostics = ref(false)
  const error = ref<FrontendError | null>(null)

  const archSupported = computed(() => Boolean(status.value?.arch_supported))
  const uvReady = computed(() => Boolean(status.value?.uv_path))
  const mlxReady = computed(() => Boolean(status.value?.mlx_venv_ready))
  const ggufReady = computed(() => Boolean(status.value?.gguf_venv_ready))
  const kbReady = computed(() => Boolean(status.value?.kb_venv_ready))
  const kbModelReady = computed(() => Boolean(status.value?.kb_model_ready))
  const llamaReady = computed(
    () => Boolean(status.value?.llama_quantize_path && status.value?.convert_script_path),
  )

  function clearError(): void {
    error.value = null
  }

  async function detect(): Promise<EnvStatus | null> {
    if (!isWailsAvailable()) return null
    detecting.value = true
    clearError()
    try {
      const res = await wailsApi.env.detect()
      status.value = res
      return res
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return null
    } finally {
      detecting.value = false
    }
  }

  async function installMLX(pypiMirror = '', upgrade = false): Promise<boolean> {
    installingMLX.value = true
    clearError()
    try {
      await wailsApi.env.installMLX(pypiMirror, upgrade)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingMLX.value = false
    }
  }

  async function installGGUF(pypiMirror = '', convertScriptPath = ''): Promise<boolean> {
    installingGGUF.value = true
    clearError()
    try {
      await wailsApi.env.installGGUF(pypiMirror, convertScriptPath)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingGGUF.value = false
    }
  }

  async function installKB(pypiMirror = ''): Promise<boolean> {
    installingKB.value = true
    clearError()
    try {
      await wailsApi.env.installKB(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingKB.value = false
    }
  }

  async function downloadKBModel(): Promise<boolean> {
    downloadingKBModel.value = true
    clearError()
    try {
      await wailsApi.env.downloadKBModel()
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      downloadingKBModel.value = false
    }
  }

  async function exportDiagnostics(destPath: string): Promise<boolean> {
    exportingDiagnostics.value = true
    clearError()
    try {
      await wailsApi.env.exportDiagnostics(destPath)
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      exportingDiagnostics.value = false
    }
  }

  return {
    status,
    detecting,
    installingMLX,
    installingGGUF,
    installingKB,
    downloadingKBModel,
    exportingDiagnostics,
    error,
    archSupported,
    uvReady,
    mlxReady,
    ggufReady,
    kbReady,
    kbModelReady,
    llamaReady,
    detect,
    installMLX,
    installGGUF,
    installKB,
    downloadKBModel,
    exportDiagnostics,
    clearError,
  }
})
