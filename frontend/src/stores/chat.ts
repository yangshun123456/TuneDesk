import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  EVENTS,
  FrontendError,
  isWailsAvailable,
  onEvent,
  parseAppError,
  wailsApi,
  type ChatDeltaPayload,
  type ChatErrorPayload,
  type ChatMessage,
  type ChatRequest,
  type ChatSession,
  type CodeSnippets,
  type ServerConfig,
  type ServerStatus,
} from '@/lib/wails'

const defaultServerStatus = (): ServerStatus => ({
  running: false,
  state: 'stopped',
  host: '127.0.0.1',
  port: 8080,
  model_label: '',
  pid: 0,
  started_at: 0,
  has_api_key: false,
  is_vlm: false,
  error_message: '',
})

export const useChatStore = defineStore('chat', () => {
  const serverStatus = ref<ServerStatus>(defaultServerStatus())
  const snippets = ref<CodeSnippets | null>(null)
  const serverBusy = ref(false)

  const sessions = ref<ChatSession[]>([])
  const currentSessionId = ref('')
  const messages = ref<ChatMessage[]>([])
  const streaming = ref(false)
  const streamingSessionId = ref('')
  const streamingReasoning = ref('')
  const streamingContent = ref('')
  const loadingSessions = ref(false)
  const loadingMessages = ref(false)
  const imageDataURLs = ref<Record<string, string>>({})
  const failedImages = ref<Record<string, boolean>>({})
  const error = ref<FrontendError | null>(null)
  const inflightImages = new Set<string>()

  let unsubs: Array<() => void> = []
  let initialized = false
  let streamToken = 0
  let activeStreamToken = 0

  const currentSession = computed<ChatSession | null>(
    () => sessions.value.find((s) => s.id === currentSessionId.value) ?? null,
  )
  const isVLM = computed(() => Boolean(serverStatus.value?.is_vlm))

  async function ensureImageDataURL(fileName: string): Promise<string> {
    const clean = (fileName || '').trim()
    if (!clean || !isWailsAvailable()) return ''
    if (imageDataURLs.value[clean]) return imageDataURLs.value[clean]
    if (failedImages.value[clean] || inflightImages.has(clean)) return ''
    inflightImages.add(clean)
    try {
      const url = await wailsApi.chat.readImageDataURL(clean)
      if (url) {
        imageDataURLs.value = { ...imageDataURLs.value, [clean]: url }
      } else {
        failedImages.value = { ...failedImages.value, [clean]: true }
      }
      return url
    } catch {
      failedImages.value = { ...failedImages.value, [clean]: true }
      return ''
    } finally {
      inflightImages.delete(clean)
    }
  }

  function clearError(): void {
    error.value = null
  }

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  function resetStreaming(expectedToken?: number): void {
    if (expectedToken !== undefined && expectedToken !== activeStreamToken) {
      return
    }
    streaming.value = false
    streamingSessionId.value = ''
    streamingReasoning.value = ''
    streamingContent.value = ''
  }

  // ---------- 本地 API 服务 ----------

  async function refreshServerStatus(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      serverStatus.value = await wailsApi.server.status()
      snippets.value = await wailsApi.server.snippets()
    } catch (err) {
      setError(err)
    }
  }

  async function refreshSnippets(): Promise<CodeSnippets | null> {
    if (!isWailsAvailable()) return null
    try {
      const next = await wailsApi.server.snippets()
      snippets.value = next
      return next
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function startServer(cfg: ServerConfig): Promise<boolean> {
    serverBusy.value = true
    clearError()
    try {
      await wailsApi.server.start(cfg)
      await refreshServerStatus()
      return true
    } catch (err) {
      setError(err)
      await refreshServerStatus()
      return false
    } finally {
      serverBusy.value = false
    }
  }

  async function stopServer(): Promise<boolean> {
    serverBusy.value = true
    clearError()
    try {
      await wailsApi.server.stop()
      await refreshServerStatus()
      return true
    } catch (err) {
      setError(err)
      return false
    } finally {
      serverBusy.value = false
    }
  }

  // ---------- 会话与消息 ----------

  async function loadSessions(): Promise<ChatSession[]> {
    if (!isWailsAvailable()) return []
    loadingSessions.value = true
    try {
      const list = await wailsApi.chat.listSessions()
      sessions.value = list
      if (!currentSessionId.value && list.length > 0) {
        currentSessionId.value = list[0].id
      } else if (
        currentSessionId.value &&
        !list.some((item) => item.id === currentSessionId.value)
      ) {
        currentSessionId.value = list[0]?.id ?? ''
      }
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingSessions.value = false
    }
  }

  async function loadMessages(sessionId: string): Promise<ChatMessage[]> {
    if (!sessionId || !isWailsAvailable()) {
      messages.value = []
      return []
    }
    loadingMessages.value = true
    try {
      const list = await wailsApi.chat.listMessages(sessionId)
      if (currentSessionId.value === sessionId) {
        messages.value = list
      }
      return list
    } catch (err) {
      setError(err)
      return []
    } finally {
      loadingMessages.value = false
    }
  }

  async function selectSession(sessionId: string): Promise<void> {
    currentSessionId.value = sessionId
    await loadMessages(sessionId)
  }

  async function createSession(
    title: string,
    systemPrompt = '',
    modelLabel = '',
  ): Promise<ChatSession | null> {
    clearError()
    try {
      const sess = await wailsApi.chat.createSession(title, systemPrompt, modelLabel)
      sessions.value = [sess, ...sessions.value]
      currentSessionId.value = sess.id
      messages.value = []
      return sess
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function renameSession(id: string, title: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.chat.renameSession(id, title)
      await loadSessions()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function deleteSession(id: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.chat.deleteSession(id)
      await loadSessions()
      await loadMessages(currentSessionId.value)
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function clearSession(id: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.chat.clearSession(id)
      if (currentSessionId.value === id) {
        messages.value = []
      }
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  // ---------- 流式对话 ----------

  async function sendMessage(
    req: ChatRequest,
    kbId?: string,
    kbTopK?: number,
  ): Promise<ChatMessage | null> {
    clearError()
    const effectiveKbId = (kbId ?? req.kb_id ?? '').trim()
    const effectiveTopK = kbTopK ?? req.kb_top_k
    const payload: ChatRequest = {
      ...req,
      ...(effectiveKbId ? { kb_id: effectiveKbId } : {}),
      ...(effectiveKbId && effectiveTopK && effectiveTopK > 0 ? { kb_top_k: effectiveTopK } : {}),
    }
    const myToken = ++streamToken
    activeStreamToken = myToken
    currentSessionId.value = payload.session_id
    streaming.value = true
    streamingSessionId.value = payload.session_id
    streamingReasoning.value = ''
    streamingContent.value = ''

    const optimisticUser: ChatMessage = {
      id: `local-user-${Date.now()}-${myToken}`,
      session_id: payload.session_id,
      role: 'user',
      content: payload.prompt,
      reasoning: '',
      ttft_ms: 0,
      tok_per_sec: 0,
      model_label: serverStatus.value.model_label,
      created_at: Date.now(),
    }
    messages.value = [...messages.value, optimisticUser]

    try {
      const doneMsg = await wailsApi.chat.sendStream(payload)
      if (activeStreamToken !== myToken) {
        return null
      }
      resetStreaming(myToken)
      await loadMessages(payload.session_id)
      await loadSessions()
      return doneMsg
    } catch (err) {
      if (activeStreamToken !== myToken) {
        return null
      }
      const parsed = parseAppError(err)
      resetStreaming(myToken)
      if (parsed.code !== 'canceled') {
        error.value = new FrontendError(parsed)
      }
      await loadMessages(payload.session_id)
      return null
    }
  }

  async function stopStream(): Promise<void> {
    if (!isWailsAvailable()) return
    try {
      await wailsApi.chat.stop()
    } catch (err) {
      setError(err)
    }
  }

  async function init(): Promise<void> {
    if (!initialized) {
      initialized = true
      unsubs.push(
        onEvent<ServerStatus>(EVENTS.SERVER_STATUS, (st) => {
          serverStatus.value = st
          void refreshSnippets()
        }),
        onEvent<ChatDeltaPayload>(EVENTS.CHAT_DELTA, (delta) => {
          if (!streaming.value || delta.session_id !== streamingSessionId.value) return
          // 后端 ChatDelta 发送的是截至当前的完整快照，直接替换避免重复拼接。
          streamingReasoning.value = delta.reasoning
          streamingContent.value = delta.content
        }),
        onEvent<ChatMessage>(EVENTS.CHAT_DONE, (doneMsg) => {
          if (doneMsg.session_id === streamingSessionId.value) {
            resetStreaming()
          }
          if (currentSessionId.value === doneMsg.session_id) {
            const idx = messages.value.findIndex((m) => m.id === doneMsg.id)
            if (idx === -1) {
              messages.value = [...messages.value, doneMsg]
            } else {
              const next = [...messages.value]
              next[idx] = {
                ...next[idx],
                ...doneMsg,
                citations: doneMsg.citations ?? next[idx].citations,
              }
              messages.value = next
            }
          }
        }),
        onEvent<ChatErrorPayload>(EVENTS.CHAT_ERROR, (errEv) => {
          // 取消事件由对应 sendMessage 的单调 token 路径统一复位，防止旧流误清同会话新流状态。
          if (errEv.code === 'canceled') {
            return
          }
          if (errEv.session_id === streamingSessionId.value) {
            resetStreaming()
          }
          error.value = new FrontendError(errEv)
        }),
      )
    }
    if (isWailsAvailable()) {
      await Promise.all([refreshServerStatus(), loadSessions()])
      if (currentSessionId.value) {
        await loadMessages(currentSessionId.value)
      }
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
    serverStatus,
    snippets,
    serverBusy,
    sessions,
    currentSessionId,
    currentSession,
    isVLM,
    imageDataURLs,
    failedImages,
    messages,
    streaming,
    streamingSessionId,
    streamingReasoning,
    streamingContent,
    loadingSessions,
    loadingMessages,
    error,
    init,
    dispose,
    refreshServerStatus,
    refreshSnippets,
    startServer,
    stopServer,
    loadSessions,
    loadMessages,
    selectSession,
    createSession,
    renameSession,
    deleteSession,
    clearSession,
    sendMessage,
    stopStream,
    ensureImageDataURL,
    clearError,
  }
})
