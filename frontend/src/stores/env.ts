import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  FrontendError,
  isWailsAvailable,
  parseAppError,
  wailsApi,
  type BackendCapabilities,
  type CacheCleanupResult,
  type CacheScanReport,
  type EnvStatus,
  type GPUInfo,
} from '@/lib/wails'

export const useEnvStore = defineStore('env', () => {
  const status = ref<EnvStatus | null>(null)
  const detecting = ref(false)
  const installingRuntime = ref(false)
  const installingMLX = ref(false)
  const installingGGUF = ref(false)
  const downloadingGGUFScript = ref(false)
  const installingKB = ref(false)
  const downloadingKBModel = ref(false)
  const installingASR = ref(false)
  const installingVLM = ref(false)
  const installingMLXAudio = ref(false)
  const installingQwenAudio = ref(false)
  const installingTorchPillow = ref(false)
  const exportingDiagnostics = ref(false)
  const cacheReport = ref<CacheScanReport | null>(null)
  const scanningCache = ref(false)
  const cleaningCache = ref(false)
  const error = ref<FrontendError | null>(null)

  const archSupported = computed(() => Boolean(status.value?.arch_supported))
  const backend = computed<'mlx' | 'torch'>(() =>
    status.value?.backend === 'torch' ? 'torch' : 'mlx',
  )
  const isTorch = computed(() => backend.value === 'torch')
  const uvReady = computed(() => Boolean(status.value?.uv_path))
  const mlxReady = computed(() => Boolean(status.value?.mlx_venv_ready))
  const runtimeReady = computed(() => {
    if (!status.value) return false
    if (typeof status.value.runtime_venv_ready === 'boolean') {
      return status.value.runtime_venv_ready || (!isTorch.value && Boolean(status.value.mlx_venv_ready))
    }
    return Boolean(status.value.mlx_venv_ready)
  })
  const provider = computed(() => status.value?.provider || (isTorch.value ? '' : 'mlx'))
  const providerMismatch = computed(() => Boolean(status.value?.provider_mismatch))
  const capabilities = computed<BackendCapabilities | null>(() => status.value?.capabilities ?? null)
  const vramGB = computed(() => status.value?.vram_gb ?? 0)
  const gpuCandidates = computed<GPUInfo[]>(() => status.value?.gpu_candidates ?? [])
  const llamaServerPath = computed(() => status.value?.llama_server_path || '')
  const ggufReady = computed(() => Boolean(status.value?.gguf_venv_ready))
  const kbReady = computed(() => Boolean(status.value?.kb_venv_ready))
  const kbModelReady = computed(() => Boolean(status.value?.kb_model_ready))
  const asrReady = computed(() => Boolean(status.value?.asr_venv_ready))
  const vlmReady = computed(() => Boolean(status.value?.vlm_venv_ready))
  const mlxAudioReady = computed(() => Boolean(status.value?.mlx_audio_venv_ready))
  const mlxAudioVersion = computed(() => status.value?.mlx_audio_version || '')
  const qwenAudioReady = computed(() => Boolean(status.value?.qwen_audio_venv_ready))
  const qwenAudioPackages = computed(() => status.value?.qwen_audio_packages || '')
  const qwenAudioProvider = computed(() => status.value?.qwen_audio_provider || '')
  const qwenAudioProviderMismatch = computed(() => Boolean(status.value?.qwen_audio_provider_mismatch))
  const torchPillowReady = computed(() => Boolean(status.value?.torch_pillow_ready))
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

  async function installRuntime(pypiMirror = '', upgrade = false): Promise<boolean> {
    installingRuntime.value = true
    installingMLX.value = true
    clearError()
    try {
      await wailsApi.env.installRuntime(pypiMirror, upgrade)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingRuntime.value = false
      installingMLX.value = false
    }
  }

  async function installMLX(pypiMirror = '', upgrade = false): Promise<boolean> {
    return installRuntime(pypiMirror, upgrade)
  }

  async function downloadGGUFScript(): Promise<string | null> {
    downloadingGGUFScript.value = true
    clearError()
    try {
      const outPath = await wailsApi.env.downloadGGUFScript()
      await detect()
      return outPath
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return null
    } finally {
      downloadingGGUFScript.value = false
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

  async function installASR(pypiMirror = ''): Promise<boolean> {
    installingASR.value = true
    clearError()
    try {
      await wailsApi.env.installASR(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingASR.value = false
    }
  }

  async function installVLM(pypiMirror = ''): Promise<boolean> {
    installingVLM.value = true
    clearError()
    try {
      await wailsApi.env.installVLM(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingVLM.value = false
    }
  }

  async function installMLXAudio(pypiMirror = ''): Promise<boolean> {
    installingMLXAudio.value = true
    clearError()
    try {
      await wailsApi.env.installMLXAudio(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingMLXAudio.value = false
    }
  }

  async function installQwenAudio(pypiMirror = ''): Promise<boolean> {
    installingQwenAudio.value = true
    clearError()
    try {
      await wailsApi.env.installQwenAudio(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingQwenAudio.value = false
    }
  }

  async function installTorchPillow(pypiMirror = ''): Promise<boolean> {
    installingTorchPillow.value = true
    clearError()
    try {
      await wailsApi.env.installTorchPillow(pypiMirror)
      await detect()
      return true
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return false
    } finally {
      installingTorchPillow.value = false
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

  async function scanCache(): Promise<CacheScanReport | null> {
    if (!isWailsAvailable()) return null
    scanningCache.value = true
    clearError()
    try {
      const report = await wailsApi.env.scanCache()
      cacheReport.value = report
      return report
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return null
    } finally {
      scanningCache.value = false
    }
  }

  async function cleanCache(ids: string[] = []): Promise<CacheCleanupResult | null> {
    cleaningCache.value = true
    clearError()
    try {
      const res = await wailsApi.env.cleanCache(ids)
      await scanCache()
      return res
    } catch (err) {
      error.value = new FrontendError(parseAppError(err))
      return null
    } finally {
      cleaningCache.value = false
    }
  }

  return {
    status,
    detecting,
    installingRuntime,
    installingMLX,
    installingGGUF,
    downloadingGGUFScript,
    installingKB,
    downloadingKBModel,
    installingASR,
    installingVLM,
    installingMLXAudio,
    installingQwenAudio,
    installingTorchPillow,
    exportingDiagnostics,
    cacheReport,
    scanningCache,
    cleaningCache,
    error,
    archSupported,
    backend,
    isTorch,
    uvReady,
    mlxReady,
    runtimeReady,
    provider,
    providerMismatch,
    capabilities,
    vramGB,
    gpuCandidates,
    llamaServerPath,
    ggufReady,
    kbReady,
    kbModelReady,
    asrReady,
    vlmReady,
    mlxAudioReady,
    mlxAudioVersion,
    qwenAudioReady,
    qwenAudioPackages,
    qwenAudioProvider,
    qwenAudioProviderMismatch,
    torchPillowReady,
    llamaReady,
    detect,
    installRuntime,
    installMLX,
    downloadGGUFScript,
    installGGUF,
    installKB,
    downloadKBModel,
    installASR,
    installVLM,
    installMLXAudio,
    installQwenAudio,
    installTorchPillow,
    exportDiagnostics,
    scanCache,
    cleanCache,
    clearError,
  }
})
