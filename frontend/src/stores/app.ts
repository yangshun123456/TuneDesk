import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type Settings,
  type SysSnapshot,
  type TokenStatus,
} from '@/lib/wails'

export type WorkbenchRoute =
  | 'home'
  | 'models'
  | 'datasets'
  | 'train'
  | 'adapters'
  | 'export'
  | 'kb'
  | 'voice'
  | 'server'
  | 'chat'
  | 'settings'

export const useAppStore = defineStore('app', () => {
  const version = ref('0.1.0')
  const currentRoute = ref<WorkbenchRoute>('home')
  const sysStats = ref<SysSnapshot | null>(null)
  const settings = ref<Settings | null>(null)
  const tokenStatus = ref<TokenStatus>({ configured: false, source: '' })
  const wailsReady = ref(isWailsAvailable())
  const loading = ref(false)
  const error = ref<FrontendError | null>(null)
  const onboardingOpen = ref(false)

  let unsubs: Array<() => void> = []
  let initialized = false

  const usedMemRatio = computed(() => {
    const snap = sysStats.value
    if (!snap || snap.total_mem_bytes <= 0) return 0
    return Math.min(1, snap.used_mem_bytes / snap.total_mem_bytes)
  })

  const totalMemGB = computed(() => {
    const snap = sysStats.value
    if (!snap) return 0
    return snap.total_mem_bytes / (1024 * 1024 * 1024)
  })

  const usedMemGB = computed(() => {
    const snap = sysStats.value
    if (!snap) return 0
    return snap.used_mem_bytes / (1024 * 1024 * 1024)
  })

  const freeDiskGB = computed(() => {
    const snap = sysStats.value
    if (!snap) return 0
    return snap.free_disk_bytes / (1024 * 1024 * 1024)
  })

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  function clearError(): void {
    error.value = null
  }

  function setRoute(route: WorkbenchRoute): void {
    currentRoute.value = route
  }

  async function refreshSysStats(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      sysStats.value = await wailsApi.sys.snapshot()
    } catch (err) {
      setError(err)
    }
  }

  async function loadSettings(): Promise<Settings | null> {
    if (!isWailsAvailable()) return null
    try {
      const cfg = await wailsApi.settings.get()
      settings.value = cfg
      onboardingOpen.value = !cfg.onboarding_done
      return cfg
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function saveSettings(next: Settings): Promise<boolean> {
    try {
      await wailsApi.settings.save(next)
      settings.value = await wailsApi.settings.get()
      onboardingOpen.value = !settings.value.onboarding_done
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function refreshTokenStatus(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      tokenStatus.value = await wailsApi.settings.getHFTokenStatus()
    } catch (err) {
      setError(err)
    }
  }

  async function setHFToken(token: string): Promise<boolean> {
    try {
      await wailsApi.settings.setHFToken(token)
      await refreshTokenStatus()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function deleteHFToken(): Promise<boolean> {
    try {
      await wailsApi.settings.deleteHFToken()
      await refreshTokenStatus()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function init(): Promise<void> {
    wailsReady.value = isWailsAvailable()
    if (!initialized) {
      initialized = true
      unsubs.push(
        onEvent<SysSnapshot>(EVENTS.SYS_STATS, (snap) => {
          sysStats.value = snap
        }),
      )
    }
    if (!wailsReady.value) return

    loading.value = true
    clearError()
    try {
      const [ver, initErr] = await Promise.all([
        wailsApi.appVersion(),
        wailsApi.initError(),
      ])
      version.value = ver
      if (initErr) {
        error.value = new FrontendError({
          code: 'init_failed',
          user_message: initErr,
          raw_detail: initErr,
        })
        return
      }
      const [snap, cfg, tok] = await Promise.all([
        wailsApi.sys.snapshot(),
        wailsApi.settings.get(),
        wailsApi.settings.getHFTokenStatus(),
      ])
      sysStats.value = snap
      settings.value = cfg
      tokenStatus.value = tok
      onboardingOpen.value = !cfg.onboarding_done
    } catch (err) {
      setError(err)
    } finally {
      loading.value = false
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
    version,
    currentRoute,
    sysStats,
    settings,
    tokenStatus,
    wailsReady,
    loading,
    error,
    onboardingOpen,
    usedMemRatio,
    totalMemGB,
    usedMemGB,
    freeDiskGB,
    init,
    dispose,
    setRoute,
    refreshSysStats,
    loadSettings,
    saveSettings,
    refreshTokenStatus,
    setHFToken,
    deleteHFToken,
    clearError,
  }
})
