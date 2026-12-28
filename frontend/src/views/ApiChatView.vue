<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Edit3,
  Eraser,
  Eye,
  EyeOff,
  FolderOpen,
  ImagePlus,
  Loader2,
  MessageSquarePlus,
  Play,
  Plus,
  Send,
  Square,
  Trash2,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import { basenamePath, copyToClipboard, formatServerState } from '@/lib/format'
import { renderMarkdown } from '@/lib/markdown'
import { parseTaskConflict, wailsApi, type ChatMessage, type ChatTurn } from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useChatStore } from '@/stores/chat'
import { useDatasetsStore } from '@/stores/datasets'
import { useEnvStore } from '@/stores/env'
import { useKBStore } from '@/stores/kb'
import { useModelsStore } from '@/stores/models'
import { useTrainStore } from '@/stores/train'

const appStore = useAppStore()
const envStore = useEnvStore()
const modelsStore = useModelsStore()
const trainStore = useTrainStore()
const datasetsStore = useDatasetsStore()
const kbStore = useKBStore()
const chatStore = useChatStore()
const workbench = useWorkbench()

// API 服务配置
const modelSourceMode = ref<'dir' | 'gguf'>('dir')
const serverForm = ref({
  model_id: '',
  gguf_path: '',
  gpu_layers: -1,
  adapter_id: '',
  checkpoint: '',
  lan_enabled: false,
  port: 8080,
  api_key: '',
})
const showApiKey = ref(false)
const snippetsOpen = ref(false)
const copiedSnippet = ref<'curl' | 'python' | 'url' | ''>('')

// 会话与聊天参数
const systemPrompt = ref('你是一个专业、简洁且严谨的中文助手。')
const temperature = ref(0.7)
const topP = ref(0.95)
const maxTokens = ref(1024)
const draft = ref('')
const chatScrollEl = ref<HTMLDivElement | null>(null)
const selectedKbId = ref('')
const kbTopK = 4
const expandedCitations = ref<Record<string, boolean>>({})
const pendingImagePaths = ref<string[]>([])
const lightboxImageURL = ref('')

// 重命名 / 删除会话
const renameTarget = ref<{ id: string; title: string } | null>(null)
const deleteSessionId = ref('')

// 修正并加入训练集弹窗
const curateOpen = ref(false)
const curateUserPrompt = ref('')
const curateAssistantReply = ref('')
const curateSystemPrompt = ref('')
const curateMode = ref<'append' | 'create'>('append')
const curateDatasetId = ref('')
const curateNewName = ref('')
const curating = ref(false)

const selectedAdapter = computed(() =>
  trainStore.adapters.find((a) => a.id === serverForm.value.adapter_id) ?? null,
)

const completedGGUFJobs = computed(() =>
  trainStore.exportJobs.filter(
    (j) =>
      j.status === 'completed' &&
      j.output_path &&
      j.output_path.toLowerCase().endsWith('.gguf'),
  ),
)

const hasCustomGGUFPath = computed(() => {
  const path = serverForm.value.gguf_path.trim()
  if (!path) return false
  return !completedGGUFJobs.value.some((j) => j.output_path === path)
})

const canStartServer = computed(() =>
  modelSourceMode.value === 'gguf'
    ? Boolean(serverForm.value.gguf_path.trim())
    : Boolean(serverForm.value.model_id),
)

function switchModelSourceMode(mode: 'dir' | 'gguf'): void {
  if (isServerRunning.value || modelSourceMode.value === mode) return
  modelSourceMode.value = mode
  if (mode === 'gguf') {
    // Decision 1.A：GGUF 模式必须清空并隐藏 LoRA Adapter 与目录模型选择。
    serverForm.value.adapter_id = ''
    serverForm.value.checkpoint = ''
    if (!serverForm.value.gguf_path && completedGGUFJobs.value.length > 0) {
      serverForm.value.gguf_path = completedGGUFJobs.value[0].output_path
    }
  } else {
    serverForm.value.gguf_path = ''
    if (!serverForm.value.model_id && modelsStore.chatModels.length > 0) {
      serverForm.value.model_id = modelsStore.chatModels[0].id
    }
  }
}

async function pickGGUFFile(): Promise<void> {
  try {
    const file = await wailsApi.dialog.pickGGUFFile()
    if (file) {
      serverForm.value.gguf_path = file
      serverForm.value.adapter_id = ''
      serverForm.value.checkpoint = ''
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择 GGUF 文件失败', 'err')
  }
}

const selectedKb = computed(() =>
  kbStore.bases.find((b) => b.id === selectedKbId.value) ?? null,
)

const messagesDatasets = computed(() =>
  datasetsStore.datasets.filter((d) => d.format_type === 'messages'),
)

const isServerRunning = computed(() => chatStore.serverStatus.state === 'running')
const isServerBusyState = computed(
  () => chatStore.serverBusy || chatStore.serverStatus.state === 'starting',
)
const sessionHasImages = computed(() =>
  chatStore.messages.some((m) => Array.isArray(m.attachments) && m.attachments.length > 0),
)
const needsWindowsPillowBanner = computed(
  () =>
    envStore.isTorch &&
    !envStore.torchPillowReady &&
    (chatStore.isVLM || (chatStore.error?.userMessage || '').toLowerCase().includes('pillow')),
)
const needsMacVLMBanner = computed(
  () =>
    !envStore.isTorch &&
    !envStore.vlmReady &&
    ((chatStore.error?.userMessage || '').includes('mlx-vlm') ||
      (chatStore.error?.userMessage || '').includes('vlm-venv')),
)

watch(
  () => serverForm.value.adapter_id,
  () => {
    if (!selectedAdapter.value) {
      serverForm.value.checkpoint = ''
    } else if (
      serverForm.value.checkpoint &&
      !selectedAdapter.value.checkpoints?.some((c) => c.filename === serverForm.value.checkpoint)
    ) {
      serverForm.value.checkpoint = ''
    }
  },
)

watch(
  () => chatStore.currentSessionId,
  () => {
    expandedCitations.value = {}
    pendingImagePaths.value = []
    const sess = chatStore.currentSession
    if (sess) {
      systemPrompt.value = sess.system_prompt || ''
    }
  },
)

watch(
  () => kbStore.bases,
  (list) => {
    if (selectedKbId.value && !list.some((b) => b.id === selectedKbId.value)) {
      selectedKbId.value = ''
    }
  },
)

watch(
  () => chatStore.messages,
  (list) => {
    for (const msg of list) {
      if (Array.isArray(msg.attachments)) {
        for (const att of msg.attachments) {
          if (att?.file_name && !chatStore.imageDataURLs[att.file_name]) {
            void chatStore.ensureImageDataURL(att.file_name)
          }
        }
      }
    }
  },
  { immediate: true },
)

watch(
  () => [chatStore.messages.length, chatStore.streamingContent, chatStore.streamingReasoning],
  async () => {
    await nextTick()
    if (chatScrollEl.value) {
      chatScrollEl.value.scrollTop = chatScrollEl.value.scrollHeight
    }
  },
)

onMounted(async () => {
  await Promise.all([
    envStore.detect(),
    modelsStore.scanAndList(),
    trainStore.loadAdapters(),
    trainStore.loadExportJobs(),
    datasetsStore.loadDatasets(),
    kbStore.loadBases(),
    chatStore.refreshServerStatus(),
    chatStore.loadSessions(),
  ])
  if (!serverForm.value.model_id && modelsStore.chatModels.length > 0) {
    serverForm.value.model_id = modelsStore.chatModels[0].id
  }
  if (appStore.settings?.default_port) {
    serverForm.value.port = appStore.settings.default_port
  }
  if (chatStore.currentSessionId) {
    await chatStore.loadMessages(chatStore.currentSessionId)
  }
  if (messagesDatasets.value.length > 0) {
    curateDatasetId.value = messagesDatasets.value[0].id
  }
})

async function handleStartServer(): Promise<void> {
  const isGGUF = modelSourceMode.value === 'gguf'
  if (isGGUF && !serverForm.value.gguf_path.trim()) {
    workbench.notify('请先选择要加载的 GGUF 模型文件', 'warn')
    return
  }
  if (!isGGUF && !serverForm.value.model_id) {
    workbench.notify('请先选择要挂载的本地模型', 'warn')
    return
  }
  const rawLayers = String(serverForm.value.gpu_layers ?? '').trim()
  const parsedLayers = rawLayers === '' ? -1 : Number(rawLayers)
  const gpuLayers = Number.isFinite(parsedLayers) ? parsedLayers : -1
  const ok = await chatStore.startServer({
    model_id: isGGUF ? '' : serverForm.value.model_id,
    gguf_path: isGGUF ? serverForm.value.gguf_path.trim() : '',
    gpu_layers: isGGUF ? gpuLayers : 0,
    adapter_id: isGGUF ? '' : serverForm.value.adapter_id,
    checkpoint: isGGUF ? '' : serverForm.value.checkpoint,
    host: serverForm.value.lan_enabled ? '0.0.0.0' : '127.0.0.1',
    port: Number(serverForm.value.port) || 8080,
    api_key: serverForm.value.api_key.trim(),
    default_temp: Number(temperature.value),
    default_top_p: Number(topP.value),
    default_max_tokens: Number(maxTokens.value),
  })
  if (ok) {
    workbench.notify('本地 API 服务已启动', 'ok')
    return
  }
  const conflict = parseTaskConflict(chatStore.error)
  if (conflict) {
    chatStore.clearError()
    workbench.resolveConflict(conflict, () => handleStartServer())
  }
}

async function handleStopServer(): Promise<void> {
  const ok = await chatStore.stopServer()
  if (ok) workbench.notify('本地 API 服务已停止', 'info')
}

async function copyReply(text: string): Promise<void> {
  const ok = await copyToClipboard(text)
  workbench.notify(ok ? '已复制回复内容' : '复制失败，请手动选择文本复制', ok ? 'ok' : 'warn')
}

async function copyCode(key: 'curl' | 'python' | 'url', text: string): Promise<void> {
  const ok = await copyToClipboard(text)
  if (ok) {
    copiedSnippet.value = key
    window.setTimeout(() => {
      if (copiedSnippet.value === key) copiedSnippet.value = ''
    }, 1600)
  }
}

function applySamplingPreset(preset: 'precise' | 'balanced' | 'creative'): void {
  if (preset === 'precise') {
    temperature.value = 0.1
    topP.value = 0.85
  } else if (preset === 'balanced') {
    temperature.value = 0.7
    topP.value = 0.95
  } else {
    temperature.value = 1.0
    topP.value = 0.98
  }
}

async function handleCreateSession(): Promise<void> {
  const sess = await chatStore.createSession(
    `新会话 ${chatStore.sessions.length + 1}`,
    systemPrompt.value.trim(),
    chatStore.serverStatus.model_label,
  )
  if (sess) workbench.notify('已创建新会话', 'ok')
}

async function submitRename(): Promise<void> {
  if (!renameTarget.value || !renameTarget.value.title.trim()) return
  const ok = await chatStore.renameSession(renameTarget.value.id, renameTarget.value.title.trim())
  if (ok) {
    renameTarget.value = null
    workbench.notify('已重命名会话', 'ok')
  }
}

async function confirmDeleteSession(): Promise<void> {
  if (!deleteSessionId.value) return
  const ok = await chatStore.deleteSession(deleteSessionId.value)
  if (ok) {
    deleteSessionId.value = ''
    workbench.notify('已删除会话', 'ok')
  }
}

async function pickImages(): Promise<void> {
  if (!isServerRunning.value || !chatStore.isVLM) {
    workbench.notify('请先启动识图模型（VLM）后再上传图片', 'warn')
    return
  }
  const remain = 4 - pendingImagePaths.value.length
  if (remain <= 0) {
    workbench.notify('单条消息最多附带 4 张图片', 'warn')
    return
  }
  try {
    const picked = await wailsApi.dialog.pickImageFiles()
    if (!Array.isArray(picked) || picked.length === 0) return
    const merged = [...pendingImagePaths.value]
    for (const p of picked) {
      if (p && !merged.includes(p)) {
        merged.push(p)
      }
      if (merged.length >= 4) break
    }
    pendingImagePaths.value = merged
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择图片失败', 'err')
  }
}

function removePendingImage(idx: number): void {
  pendingImagePaths.value = pendingImagePaths.value.filter((_, i) => i !== idx)
}

async function handleInstallPillowFromChat(): Promise<void> {
  const ok = await envStore.installTorchPillow(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) {
    chatStore.clearError()
    workbench.notify('已补装 pillow 识图依赖，请重新启动识图模型', 'ok')
  }
}

async function handleInstallVLMFromChat(): Promise<void> {
  const ok = await envStore.installVLM(appStore.settings?.pypi_mirror || 'tsinghua')
  if (ok) {
    chatStore.clearError()
    workbench.notify('已安装 vlm-venv（mlx-vlm），请重新启动识图模型', 'ok')
  }
}

async function handleSend(): Promise<void> {
  const prompt = draft.value.trim()
  const images = [...pendingImagePaths.value]
  if ((!prompt && images.length === 0) || chatStore.streaming) return
  if (!isServerRunning.value) {
    workbench.notify('请先启动顶部的本地 API 服务再发送消息', 'warn')
    return
  }
  if (images.length > 0 && !chatStore.isVLM) {
    workbench.notify('当前为纯文本模型，请切换并启动识图模型（VLM）后再发送图片', 'warn')
    return
  }
  let sessionId = chatStore.currentSessionId
  if (!sessionId) {
    const sess = await chatStore.createSession(
      (prompt || '图片对话').slice(0, 18),
      systemPrompt.value.trim(),
      chatStore.serverStatus.model_label,
    )
    if (!sess) return
    sessionId = sess.id
  }
  draft.value = ''
  pendingImagePaths.value = []
  const kbId = selectedKbId.value.trim() || undefined
  const sent = await chatStore.sendMessage(
    {
      session_id: sessionId,
      prompt,
      system_prompt: systemPrompt.value.trim(),
      system_prompt_set: true,
      temperature: Number(temperature.value),
      top_p: Number(topP.value),
      max_tokens: Number(maxTokens.value),
      ...(images.length > 0 ? { image_paths: images } : {}),
    },
    kbId,
    kbId ? kbTopK : undefined,
  )
  if (!sent && images.length > 0) {
    pendingImagePaths.value = images
  }
}

function toggleCitations(msgId: string): void {
  expandedCitations.value = {
    ...expandedCitations.value,
    [msgId]: !expandedCitations.value[msgId],
  }
}

function formatCitationScore(score: number): string {
  if (!Number.isFinite(score)) return '0.0000'
  return score.toFixed(4)
}

function handleComposerKeydown(ev: KeyboardEvent): void {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault()
    void handleSend()
  }
}

function openCurateModal(msg: ChatMessage, index: number): void {
  // 查找该条助手回复前最近的一条用户消息
  let userPrompt = ''
  for (let i = index - 1; i >= 0; i--) {
    if (chatStore.messages[i].role === 'user') {
      userPrompt = chatStore.messages[i].content
      break
    }
  }
  curateSystemPrompt.value = systemPrompt.value.trim()
  curateUserPrompt.value = userPrompt
  curateAssistantReply.value = msg.content
  if (messagesDatasets.value.length > 0) {
    curateMode.value = 'append'
    curateDatasetId.value = messagesDatasets.value[0].id
  } else {
    curateMode.value = 'create'
  }
  curateNewName.value = `对话修正集-${new Date().toLocaleDateString('zh-CN').replace(/\//g, '')}`
  curateOpen.value = true
}

async function submitCurate(): Promise<void> {
  if (!curateUserPrompt.value.trim() || !curateAssistantReply.value.trim()) {
    workbench.notify('用户问题与修正后的回答均不能为空', 'warn')
    return
  }
  const turns: ChatTurn[] = []
  if (curateSystemPrompt.value.trim()) {
    turns.push({ role: 'system', content: curateSystemPrompt.value.trim() })
  }
  turns.push({ role: 'user', content: curateUserPrompt.value.trim() })
  turns.push({ role: 'assistant', content: curateAssistantReply.value.trim() })

  curating.value = true
  try {
    if (curateMode.value === 'append') {
      if (!curateDatasetId.value) {
        workbench.notify('请选择目标 messages 格式数据集', 'warn')
        return
      }
      const ok = await datasetsStore.appendPendingMessage(curateDatasetId.value, turns)
      if (ok) {
        curateOpen.value = false
        workbench.notify('已写入该数据集的待合并队列，可在「训练数据」页合并新版本', 'ok')
      }
    } else {
      if (!curateNewName.value.trim()) {
        workbench.notify('请输入新数据集名称', 'warn')
        return
      }
      const rec = await datasetsStore.createMessages(curateNewName.value.trim(), [turns])
      if (rec) {
        curateOpen.value = false
        workbench.notify(`已新建 messages 数据集「${rec.name}」并写入样本`, 'ok')
      }
    }
  } finally {
    curating.value = false
  }
}
</script>

<template>
  <div class="chat-page">
    <ErrorCard :error="chatStore.error" @dismiss="chatStore.clearError()" />
    <ErrorCard :error="datasetsStore.error" @dismiss="datasetsStore.clearError()" />

    <!-- 顶部 API 服务控制栏 -->
    <section class="panel server-bar">
      <div class="server-bar-top">
        <div class="server-status-group">
          <span
            class="status-dot"
            :class="chatStore.serverStatus.state"
          />
          <strong class="server-state-text">
            {{ formatServerState(chatStore.serverStatus.state) }}
          </strong>
          <span v-if="isServerRunning" class="badge badge-ok tabular-nums">
            {{ chatStore.serverStatus.host }}:{{ chatStore.serverStatus.port }}
          </span>
          <span v-if="chatStore.serverStatus.model_label && isServerRunning" class="badge badge-neutral">
            {{ chatStore.serverStatus.model_label }}
          </span>
          <span v-if="isServerRunning && chatStore.isVLM" class="badge badge-accent">
            识图模型 (VLM)
          </span>
        </div>

        <div class="page-toolbar-group">
          <div class="segmented" role="tablist" aria-label="模型加载方式">
            <button
              type="button"
              class="segmented-item"
              :class="{ active: modelSourceMode === 'dir' }"
              :disabled="isServerRunning"
              @click="switchModelSourceMode('dir')"
            >
              目录模型
            </button>
            <button
              type="button"
              class="segmented-item"
              :class="{ active: modelSourceMode === 'gguf' }"
              :disabled="isServerRunning"
              @click="switchModelSourceMode('gguf')"
            >
              GGUF 文件
            </button>
          </div>
          <button type="button" class="btn btn-sm btn-secondary" @click="snippetsOpen = !snippetsOpen">
            <Code2 :size="13" />
            <span>{{ snippetsOpen ? '隐藏接入示例' : '查看接入示例' }}</span>
          </button>
          <button
            v-if="isServerRunning || chatStore.serverStatus.state === 'starting'"
            type="button"
            class="btn btn-sm btn-danger-solid"
            :disabled="chatStore.serverBusy"
            @click="handleStopServer"
          >
            <Square :size="12" />
            <span>停止服务</span>
          </button>
          <button
            v-else
            type="button"
            class="btn btn-sm btn-primary"
            :disabled="isServerBusyState || !canStartServer"
            @click="handleStartServer"
          >
            <Loader2 v-if="isServerBusyState" :size="12" class="spin" />
            <Play v-else :size="12" />
            <span>{{ isServerBusyState ? '启动中…' : '启动 API 服务' }}</span>
          </button>
        </div>
      </div>

      <div class="server-controls-grid">
        <template v-if="modelSourceMode === 'dir'">
          <div class="form-field">
            <label class="field-label">模型</label>
            <select v-model="serverForm.model_id" class="select select-sm" :disabled="isServerRunning">
              <option value="" disabled>选择本地模型</option>
              <option v-for="m in modelsStore.chatModels" :key="m.id" :value="m.id">
                {{ m.repo_id }}{{ m.capability === 'vlm' ? '（识图）' : '' }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">LoRA Adapter（可选）</label>
            <select v-model="serverForm.adapter_id" class="select select-sm" :disabled="isServerRunning">
              <option value="">不挂载 Adapter</option>
              <option v-for="a in trainStore.adapters" :key="a.id" :value="a.id">
                {{ a.name }}
              </option>
            </select>
          </div>
          <div class="form-field">
            <label class="field-label">检查点</label>
            <select v-model="serverForm.checkpoint" class="select select-sm" :disabled="isServerRunning || !selectedAdapter">
              <option value="">最终权重</option>
              <option v-for="c in selectedAdapter?.checkpoints || []" :key="c.filename" :value="c.filename">
                {{ c.filename }}
              </option>
            </select>
          </div>
        </template>
        <template v-else>
          <div class="form-field gguf-field">
            <label class="field-label">GGUF 模型文件</label>
            <div class="input-row">
              <select
                v-model="serverForm.gguf_path"
                class="select select-sm"
                :disabled="isServerRunning"
              >
                <option value="" disabled>
                  {{ completedGGUFJobs.length > 0 ? '选择已导出的 GGUF 或点击右侧浏览' : '暂无已导出记录，请点击右侧浏览' }}
                </option>
                <option
                  v-if="hasCustomGGUFPath"
                  :value="serverForm.gguf_path"
                >
                  {{ basenamePath(serverForm.gguf_path) }}（手动选择）
                </option>
                <option
                  v-for="job in completedGGUFJobs"
                  :key="job.id"
                  :value="job.output_path"
                >
                  {{ basenamePath(job.output_path) }}（{{ job.target_format.toUpperCase() }}）
                </option>
              </select>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="isServerRunning"
                @click="pickGGUFFile"
              >
                <FolderOpen :size="12" />
                <span>选择文件</span>
              </button>
            </div>
          </div>
          <div class="form-field gpu-layers-field">
            <label class="field-label" title="-1 或留空自动将全部层卸载到 GPU">GPU 层数</label>
            <input
              v-model.number="serverForm.gpu_layers"
              type="number"
              min="-1"
              class="input input-sm tabular-nums"
              placeholder="-1 自动"
              :disabled="isServerRunning"
              title="-1 或留空自动将全部层卸载到 GPU"
            />
          </div>
        </template>
        <div class="form-field port-field">
          <label class="field-label">端口</label>
          <input v-model.number="serverForm.port" type="number" class="input input-sm tabular-nums" :disabled="isServerRunning" />
        </div>
        <div class="form-field key-field">
          <label class="field-label">API Key（可选）</label>
          <div class="key-input-wrap">
            <input
              v-model="serverForm.api_key"
              :type="showApiKey ? 'text' : 'password'"
              class="input input-sm font-mono"
              placeholder="留空免鉴权"
              :disabled="isServerRunning"
            />
            <button type="button" class="btn btn-ghost btn-icon key-eye" @click="showApiKey = !showApiKey">
              <EyeOff v-if="showApiKey" :size="13" />
              <Eye v-else :size="13" />
            </button>
          </div>
        </div>
        <div class="form-field lan-field">
          <label class="checkbox-label">
            <input v-model="serverForm.lan_enabled" type="checkbox" :disabled="isServerRunning" />
            <span>允许局域网访问（0.0.0.0）</span>
          </label>
        </div>
      </div>

      <div v-if="modelSourceMode === 'gguf'" class="banner banner-info">
        <AlertTriangle :size="14" class="banner-icon" />
        <div class="banner-content">
          GGUF 模型需先融合再导出，不支持动态挂载 PEFT LoRA
        </div>
      </div>

      <div v-if="modelSourceMode === 'gguf' && !envStore.llamaServerPath" class="banner banner-warn">
        <AlertTriangle :size="14" class="banner-icon" />
        <div class="banner-content">
          未检测到 <code>llama-server</code>：请在「环境设置」中配置或安装 llama.cpp 后再启动 GGUF 推理服务。
        </div>
      </div>

      <div v-if="needsWindowsPillowBanner" class="banner banner-warn">
        <AlertTriangle :size="14" class="banner-icon" />
        <div class="banner-content">
          当前 Windows PyTorch 环境缺少识图依赖 <code>pillow</code>（将使用 <code>torch_constraints.txt</code> 保护 GPU 版本）。
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingTorchPillow"
          @click="handleInstallPillowFromChat"
        >
          <Loader2 v-if="envStore.installingTorchPillow" :size="12" class="spin" />
          <span>{{ envStore.installingTorchPillow ? '补装中…' : '一键补装 pillow' }}</span>
        </button>
      </div>

      <div v-if="needsMacVLMBanner" class="banner banner-warn">
        <AlertTriangle :size="14" class="banner-icon" />
        <div class="banner-content">
          macOS 识图模型需独立安装 <code>vlm-venv</code>（<code>mlx-vlm</code>），不影响现有 MLX 训练环境。
        </div>
        <button
          type="button"
          class="btn btn-sm btn-primary"
          :disabled="envStore.installingVLM"
          @click="handleInstallVLMFromChat"
        >
          <Loader2 v-if="envStore.installingVLM" :size="12" class="spin" />
          <span>{{ envStore.installingVLM ? '安装中…' : '一键安装 vlm-venv' }}</span>
        </button>
      </div>

      <div v-if="serverForm.lan_enabled" class="banner banner-warn">
        <AlertTriangle :size="14" class="banner-icon" />
        <div class="banner-content">
          已开启局域网监听（0.0.0.0），同一网络内的设备均可调用接口。强烈建议同时填写 API Key 以避免未授权访问。
        </div>
      </div>

      <div v-if="snippetsOpen" class="snippets-box">
        <div class="snippet-col">
          <div class="snippet-head">
            <span>curl 调用示例</span>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              @click="copyCode('curl', chatStore.snippets?.curl || '')"
            >
              <Check v-if="copiedSnippet === 'curl'" :size="12" />
              <Copy v-else :size="12" />
              <span>{{ copiedSnippet === 'curl' ? '已复制' : '复制' }}</span>
            </button>
          </div>
          <pre class="mono-box snippet-pre">{{ chatStore.snippets?.curl || '启动服务后自动生成' }}</pre>
        </div>
        <div class="snippet-col">
          <div class="snippet-head">
            <span>Python（openai SDK）示例</span>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              @click="copyCode('python', chatStore.snippets?.python || '')"
            >
              <Check v-if="copiedSnippet === 'python'" :size="12" />
              <Copy v-else :size="12" />
              <span>{{ copiedSnippet === 'python' ? '已复制' : '复制' }}</span>
            </button>
          </div>
          <pre class="mono-box snippet-pre">{{ chatStore.snippets?.python || '启动服务后自动生成' }}</pre>
        </div>
      </div>
    </section>

    <!-- 下方分栏：会话列表 + 流式聊天 -->
    <div class="chat-split">
      <!-- 会话列表 -->
      <aside class="panel sessions-panel">
        <div class="panel-header">
          <span class="section-title">对话会话</span>
          <button type="button" class="btn btn-sm btn-primary" @click="handleCreateSession">
            <Plus :size="12" />
            <span>新建</span>
          </button>
        </div>
        <div class="sessions-list">
          <div v-if="chatStore.sessions.length === 0" class="sessions-empty">
            暂无会话，发送消息或点击「新建」开始对话。
          </div>
          <div
            v-for="sess in chatStore.sessions"
            :key="sess.id"
            class="session-item"
            :class="{ active: sess.id === chatStore.currentSessionId }"
            @click="chatStore.selectSession(sess.id)"
          >
            <span class="session-title">{{ sess.title || '未命名会话' }}</span>
            <div class="session-actions" @click.stop>
              <button
                type="button"
                class="btn btn-ghost btn-icon session-btn"
                title="重命名"
                @click="renameTarget = { id: sess.id, title: sess.title }"
              >
                <Edit3 :size="12" />
              </button>
              <button
                type="button"
                class="btn btn-ghost btn-icon session-btn danger-icon"
                title="删除会话"
                @click="deleteSessionId = sess.id"
              >
                <Trash2 :size="12" />
              </button>
            </div>
          </div>
        </div>
      </aside>

      <!-- 聊天主面板 -->
      <section class="panel chat-main">
        <div class="chat-params-bar">
          <input
            v-model="systemPrompt"
            type="text"
            class="input input-sm sys-input"
            placeholder="System Prompt 系统提示词"
          />
          <div class="segmented preset-seg">
            <button type="button" class="segmented-item" :class="{ active: temperature <= 0.2 }" @click="applySamplingPreset('precise')">精确</button>
            <button type="button" class="segmented-item" :class="{ active: temperature > 0.2 && temperature < 0.9 }" @click="applySamplingPreset('balanced')">均衡</button>
            <button type="button" class="segmented-item" :class="{ active: temperature >= 0.9 }" @click="applySamplingPreset('creative')">创意</button>
          </div>
          <label class="inline-num">
            <span>温度</span>
            <input v-model.number="temperature" type="number" min="0" max="2" step="0.1" class="input input-sm num-sm tabular-nums" />
          </label>
          <label class="inline-num">
            <span>上限</span>
            <input v-model.number="maxTokens" type="number" min="64" max="8192" step="64" class="input input-sm num-md tabular-nums" />
          </label>
          <button
            type="button"
            class="btn btn-sm btn-ghost"
            title="清空当前会话消息"
            :disabled="!chatStore.currentSessionId || chatStore.messages.length === 0"
            @click="chatStore.clearSession(chatStore.currentSessionId)"
          >
            <Eraser :size="13" />
          </button>
        </div>

        <div ref="chatScrollEl" class="chat-messages">
          <div v-if="chatStore.messages.length === 0 && !chatStore.streaming" class="empty-state">
            <div class="empty-state-icon"><MessageSquarePlus :size="18" /></div>
            <h4 class="empty-state-title">开始测试微调效果</h4>
            <p class="empty-state-desc">
              先在上方启动本地 API 服务，即可进行流式对话；每条助手回复均可一键「修正并加入训练集」。
            </p>
          </div>

          <div
            v-for="(msg, idx) in chatStore.messages"
            :key="msg.id"
            class="msg-row"
            :class="msg.role"
          >
            <div class="msg-bubble" :class="msg.role">
              <details v-if="msg.role === 'assistant' && msg.reasoning" class="think-block">
                <summary>深度思考过程</summary>
                <pre class="think-pre">{{ msg.reasoning }}</pre>
              </details>
              <div
                v-if="msg.attachments && msg.attachments.length > 0"
                class="msg-images-grid"
              >
                <button
                  v-for="att in msg.attachments"
                  :key="att.file_name"
                  type="button"
                  class="msg-img-thumb"
                  :title="`点击查看大图 (${att.file_name})`"
                  @click="chatStore.imageDataURLs[att.file_name] && (lightboxImageURL = chatStore.imageDataURLs[att.file_name])"
                >
                  <img
                    v-if="chatStore.imageDataURLs[att.file_name]"
                    :src="chatStore.imageDataURLs[att.file_name]"
                    :alt="att.file_name"
                  />
                  <span v-else-if="chatStore.failedImages[att.file_name]" class="msg-img-loading">图片已丢失</span>
                  <span v-else class="msg-img-loading">加载图片…</span>
                </button>
              </div>
              <div
                v-if="msg.role === 'assistant'"
                class="msg-content md-body"
                v-html="renderMarkdown(msg.content)"
              />
              <div v-else class="msg-content">{{ msg.content }}</div>
              <div
                v-if="msg.role === 'assistant' && msg.citations && msg.citations.length > 0"
                class="citations-wrap"
              >
                <button
                  type="button"
                  class="citations-toggle"
                  :aria-expanded="Boolean(expandedCitations[msg.id])"
                  @click="toggleCitations(msg.id)"
                >
                  <BookOpen :size="12" />
                  <span class="tabular-nums">引用来源 ({{ msg.citations.length }})</span>
                  <ChevronUp v-if="expandedCitations[msg.id]" :size="12" />
                  <ChevronDown v-else :size="12" />
                </button>
                <div v-if="expandedCitations[msg.id]" class="citations-list">
                  <div
                    v-for="(cite, cIdx) in msg.citations"
                    :key="`${cite.chunk_id}-${cIdx}`"
                    class="citation-card"
                  >
                    <div class="citation-head">
                      <span class="citation-doc">{{ cite.doc_name }}</span>
                      <span class="badge badge-neutral tabular-nums">#{{ cite.chunk_index }}</span>
                      <span
                        class="badge"
                        :class="cite.mode === 'hybrid' ? 'badge-ok' : 'badge-neutral'"
                      >
                        {{ cite.mode === 'hybrid' ? '混合' : '关键词' }}
                      </span>
                      <span class="citation-score tabular-nums">
                        得分 {{ formatCitationScore(cite.score) }}
                      </span>
                    </div>
                    <div class="citation-content">{{ cite.content }}</div>
                  </div>
                </div>
              </div>
              <div v-if="msg.role === 'assistant'" class="msg-footer">
                <div class="msg-metrics tabular-nums">
                  <span v-if="msg.ttft_ms > 0">首字 {{ Math.round(msg.ttft_ms) }} ms</span>
                  <span v-if="msg.tok_per_sec > 0">{{ msg.tok_per_sec.toFixed(1) }} tok/s</span>
                </div>
                <div class="msg-actions">
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost"
                    @click="copyReply(msg.content)"
                  >
                    <Copy :size="12" />
                    <span>复制</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-sm btn-soft"
                    @click="openCurateModal(msg, idx)"
                  >
                    <MessageSquarePlus :size="12" />
                    <span>修正并加入训练集</span>
                  </button>
                </div>
              </div>
            </div>
          </div>

          <!-- 实时流式输出气泡 -->
          <div v-if="chatStore.streaming" class="msg-row assistant">
            <div class="msg-bubble assistant streaming">
              <details v-if="chatStore.streamingReasoning" class="think-block" open>
                <summary>正在深度思考…</summary>
                <pre class="think-pre">{{ chatStore.streamingReasoning }}</pre>
              </details>
              <div v-if="chatStore.streamingContent" class="msg-content md-body streaming-md">
                <div v-html="renderMarkdown(chatStore.streamingContent)" />
                <span class="stream-cursor" />
              </div>
              <div v-else class="msg-content">
                正在等待首字响应…<span class="stream-cursor" />
              </div>
            </div>
          </div>
        </div>

        <div class="chat-composer-wrap">
          <div class="composer-kb-bar">
            <label class="composer-kb-label">
              <BookOpen :size="12" class="kb-bar-icon" />
              <span>知识库</span>
              <select v-model="selectedKbId" class="select select-sm kb-select">
                <option value="">不使用知识库</option>
                <option v-for="base in kbStore.bases" :key="base.id" :value="base.id">
                  {{ base.name }}（{{ base.doc_count }} 篇）
                </option>
              </select>
            </label>
            <span v-if="selectedKb" class="badge badge-accent tabular-nums">Top-{{ kbTopK }}</span>
            <span
              v-if="selectedKb && selectedKb.chunk_count === 0"
              class="badge badge-warn"
            >
              该知识库暂无切片
            </span>
            <span
              v-else-if="selectedKb && selectedKb.vector_count === 0"
              class="badge badge-neutral"
            >
              仅关键词
            </span>
            <button
              type="button"
              class="btn btn-sm btn-secondary"
              :disabled="!isServerRunning || !chatStore.isVLM || pendingImagePaths.length >= 4"
              :title="!isServerRunning ? '请先启动本地 API 服务' : chatStore.isVLM ? '上传图片（单条最多 4 张，每张不超过 10 MiB）' : '请切换并启动识图模型 (VLM) 后上传图片'"
              @click="pickImages"
            >
              <ImagePlus :size="12" />
              <span>上传图片{{ pendingImagePaths.length > 0 ? ` (${pendingImagePaths.length}/4)` : '' }}</span>
            </button>
            <span
              v-if="isServerRunning && !chatStore.isVLM && sessionHasImages"
              class="badge badge-neutral"
              title="纯文本模型不接收历史图片，仅继续纯文本上下文"
            >
              已自动忽略历史图片
            </span>
          </div>
          <div v-if="pendingImagePaths.length > 0" class="pending-images-bar">
            <div v-for="(imgPath, idx) in pendingImagePaths" :key="imgPath" class="pending-img-chip">
              <span class="pending-img-name font-mono">{{ basenamePath(imgPath) }}</span>
              <button type="button" class="btn btn-ghost btn-icon chip-rm" @click="removePendingImage(idx)">
                <X :size="11" />
              </button>
            </div>
          </div>
          <div class="chat-composer">
            <textarea
              v-model="draft"
              class="textarea composer-input"
              rows="2"
              placeholder="输入测试消息（Enter 发送，Shift+Enter 换行）"
              @keydown="handleComposerKeydown"
            />
            <button
              v-if="chatStore.streaming"
              type="button"
              class="btn btn-danger-solid composer-btn"
              @click="chatStore.stopStream()"
            >
              <Square :size="13" />
              <span>停止</span>
            </button>
            <button
              v-else
              type="button"
              class="btn btn-primary composer-btn"
              :disabled="(!draft.trim() && pendingImagePaths.length === 0) || !isServerRunning"
              @click="handleSend"
            >
              <Send :size="13" />
              <span>发送</span>
            </button>
          </div>
        </div>
      </section>
    </div>

    <!-- 重命名会话弹窗 -->
    <div v-if="renameTarget" class="modal-backdrop" @click.self="renameTarget = null">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">重命名会话</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="renameTarget = null">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="form-field">
            <label class="field-label">新会话标题</label>
            <input v-model="renameTarget.title" type="text" class="input" @keyup.enter="submitRename" />
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="renameTarget = null">取消</button>
          <button type="button" class="btn btn-primary" :disabled="!renameTarget.title.trim()" @click="submitRename">
            保存
          </button>
        </div>
      </div>
    </div>

    <!-- 删除会话确认 -->
    <div v-if="deleteSessionId" class="modal-backdrop" @click.self="deleteSessionId = ''">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除会话确认</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteSessionId = ''">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">确定永久删除该会话及其全部聊天记录吗？</p>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteSessionId = ''">取消</button>
          <button type="button" class="btn btn-danger-solid" @click="confirmDeleteSession">确认删除</button>
        </div>
      </div>
    </div>

    <!-- 历史图片灯箱预览 -->
    <div v-if="lightboxImageURL" class="modal-backdrop" @click.self="lightboxImageURL = ''">
      <div class="lightbox-dialog" role="dialog" aria-modal="true">
        <button type="button" class="btn btn-ghost btn-icon lightbox-close" @click="lightboxImageURL = ''">
          <X :size="16" />
        </button>
        <img :src="lightboxImageURL" alt="预览大图" class="lightbox-img" />
      </div>
    </div>

    <!-- 修正并加入训练集弹窗（仅限 messages 格式） -->
    <div v-if="curateOpen" class="modal-backdrop" @click.self="!curating && (curateOpen = false)">
      <div class="modal-dialog wide" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">修正并加入训练集</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="curateOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <div class="banner banner-info">
            <div class="banner-content">
              仅支持追加至 <strong>对话格式（messages）</strong> 数据集；样本将先写入该数据集的待合并队列，不会直接改动原有训练文件。
            </div>
          </div>

          <div class="form-field">
            <label class="field-label">系统提示词（可选）</label>
            <input v-model="curateSystemPrompt" type="text" class="input" />
          </div>
          <div class="form-field">
            <label class="field-label">用户提问</label>
            <textarea v-model="curateUserPrompt" class="textarea" rows="2" />
          </div>
          <div class="form-field">
            <label class="field-label">修正后的理想回复</label>
            <textarea v-model="curateAssistantReply" class="textarea" rows="5" />
          </div>

          <div class="curate-dest">
            <label class="checkbox-label">
              <input v-model="curateMode" type="radio" value="append" :disabled="messagesDatasets.length === 0" />
              <span>追加到现有 messages 数据集（{{ messagesDatasets.length }} 个可选）</span>
            </label>
            <select
              v-if="curateMode === 'append'"
              v-model="curateDatasetId"
              class="select"
              :disabled="messagesDatasets.length === 0"
            >
              <option v-for="ds in messagesDatasets" :key="ds.id" :value="ds.id">
                {{ ds.name }}（待合并 {{ ds.pending_count }} 条）
              </option>
            </select>

            <label class="checkbox-label" style="margin-top: 6px">
              <input v-model="curateMode" type="radio" value="create" />
              <span>快速新建 messages 数据集并写入</span>
            </label>
            <input
              v-if="curateMode === 'create'"
              v-model="curateNewName"
              type="text"
              class="input"
              placeholder="输入新数据集名称"
            />
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="curateOpen = false">取消</button>
          <button type="button" class="btn btn-primary" :disabled="curating" @click="submitCurate">
            <Loader2 v-if="curating" :size="14" class="spin" />
            <span>{{ curateMode === 'append' ? '加入待合并队列' : '创建并保存' }}</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chat-page {
  display: flex;
  flex-direction: column;
  gap: 12px;
  height: calc(100vh - 96px);
  min-height: 520px;
}

.server-bar {
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  flex-shrink: 0;
}

.server-bar-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.server-status-group {
  display: flex;
  align-items: center;
  gap: 8px;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #a4afc0;
}

.status-dot.running {
  background: var(--status-ok);
}

.status-dot.starting {
  background: var(--status-warn);
}

.status-dot.failed {
  background: var(--status-err);
}

.server-state-text {
  font-size: 13px;
  color: var(--text-primary);
}

.server-controls-grid {
  display: flex;
  align-items: flex-end;
  gap: 8px;
  flex-wrap: wrap;
}

.server-controls-grid > .form-field {
  flex: 1;
  min-width: 140px;
}

.port-field {
  flex: 0 0 88px !important;
  min-width: 88px !important;
}

.gguf-field {
  flex: 2 !important;
  min-width: 240px !important;
}

.gpu-layers-field {
  flex: 0 0 92px !important;
  min-width: 92px !important;
}

.key-field {
  flex: 0 0 165px !important;
  min-width: 150px !important;
}

.key-input-wrap {
  position: relative;
}

.key-input-wrap .input {
  padding-right: 30px;
}

.key-eye {
  position: absolute;
  right: 2px;
  top: 0;
}

.lan-field {
  flex: 0 0 auto !important;
  min-width: auto !important;
  padding-bottom: 5px;
}

.snippets-box {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.snippet-col {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.snippet-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
}

.snippet-pre {
  margin: 0;
  max-height: 150px;
  font-size: 11px;
}

.chat-split {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: 230px minmax(0, 1fr);
  gap: 12px;
}

.sessions-panel {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.sessions-list {
  flex: 1;
  overflow-y: auto;
  padding: 6px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.sessions-empty {
  padding: 18px 10px;
  font-size: 12px;
  color: var(--text-secondary);
  text-align: center;
}

.session-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  padding: 7px 8px;
  border-radius: var(--radius-control);
  cursor: pointer;
}

.session-item:hover:not(.active) {
  background: var(--bg-surface);
}

.session-item.active {
  background: var(--accent-soft);
  color: var(--accent-text);
  font-weight: 600;
}

.session-title {
  flex: 1;
  min-width: 0;
  font-size: 12.5px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.session-actions {
  display: inline-flex;
  align-items: center;
  gap: 1px;
  opacity: 0.7;
}

.session-btn {
  width: 22px;
  height: 22px;
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.chat-main {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.chat-params-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: var(--bg-topbar);
  border-bottom: 1px solid var(--border-default);
  flex-wrap: wrap;
}

.sys-input {
  flex: 1;
  min-width: 180px;
}

.preset-seg .segmented-item {
  height: 22px;
  padding: 0 8px;
  font-size: 11.5px;
}

.inline-num {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  color: var(--text-secondary);
}

.num-sm {
  width: 58px;
}

.num-md {
  width: 72px;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.msg-row {
  display: flex;
}

.msg-row.user {
  justify-content: flex-end;
}

.msg-row.assistant {
  justify-content: flex-start;
}

.msg-bubble {
  max-width: 82%;
  padding: 10px 13px;
  border-radius: 9px;
  font-size: 13.5px;
  line-height: 1.6;
}

.msg-bubble.user {
  background: var(--accent);
  color: #ffffff;
}

.msg-bubble.assistant {
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  color: var(--text-primary);
}

.think-block {
  margin-bottom: 8px;
  padding: 6px 9px;
  border-radius: 5px;
  background: #ebeff5;
  font-size: 12px;
  color: var(--text-secondary);
}

.think-block summary {
  cursor: pointer;
  user-select: none;
}

.think-pre {
  margin: 6px 0 0;
  font-family: var(--font-mono);
  font-size: 11.5px;
  white-space: pre-wrap;
  word-break: break-word;
}

.msg-content {
  white-space: pre-wrap;
  word-break: break-word;
}

.msg-content.md-body {
  white-space: normal;
  line-height: 1.65;
}

.md-body :deep(> :first-child) {
  margin-top: 0;
}

.md-body :deep(> :last-child) {
  margin-bottom: 0;
}

.md-body :deep(p) {
  margin: 0 0 8px;
}

.md-body :deep(h1),
.md-body :deep(h2),
.md-body :deep(h3),
.md-body :deep(h4),
.md-body :deep(h5),
.md-body :deep(h6) {
  margin: 12px 0 6px;
  font-weight: 600;
  line-height: 1.35;
  color: var(--text-primary);
}

.md-body :deep(h1) { font-size: 16px; }
.md-body :deep(h2) { font-size: 15px; }
.md-body :deep(h3) { font-size: 14px; }
.md-body :deep(h4),
.md-body :deep(h5),
.md-body :deep(h6) { font-size: 13.5px; }

.md-body :deep(ul),
.md-body :deep(ol) {
  margin: 4px 0 8px;
  padding-left: 20px;
}

.md-body :deep(li) {
  margin: 3px 0;
}

.md-body :deep(strong) {
  font-weight: 600;
  color: var(--text-primary);
}

.md-body :deep(code) {
  padding: 1px 5px;
  border-radius: 4px;
  background: #e9eef6;
  color: #1c232d;
  font-family: var(--font-mono);
  font-size: 12.5px;
}

.md-body :deep(pre) {
  margin: 8px 0;
  padding: 10px 12px;
  border-radius: 6px;
  border: 1px solid var(--border-default);
  background: #f0f4fa;
  overflow-x: auto;
}

.md-body :deep(pre code) {
  padding: 0;
  background: transparent;
  font-size: 12px;
  line-height: 1.55;
  white-space: pre;
}

.md-body :deep(blockquote) {
  margin: 8px 0;
  padding: 4px 10px;
  border-left: 3px solid var(--accent);
  background: var(--accent-soft);
  border-radius: 0 4px 4px 0;
  color: var(--text-secondary);
}

.md-body :deep(hr) {
  margin: 10px 0;
  border: 0;
  border-top: 1px solid var(--border-default);
}

.md-body :deep(a) {
  color: var(--accent-text);
  text-decoration: underline;
}

.md-body :deep(.md-table-wrap) {
  margin: 8px 0;
  overflow-x: auto;
}

.md-body :deep(table) {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

.md-body :deep(th),
.md-body :deep(td) {
  padding: 5px 8px;
  border: 1px solid var(--border-default);
  text-align: left;
}

.md-body :deep(th) {
  background: var(--bg-surface);
  font-weight: 600;
}

.streaming-md {
  display: block;
}

.streaming-md > div {
  display: inline;
}

.msg-footer {
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px solid #e4e9f1;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.msg-metrics {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 11px;
  color: var(--text-secondary);
}

.msg-actions {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.stream-cursor {
  display: inline-block;
  width: 6px;
  height: 13px;
  margin-left: 2px;
  vertical-align: -2px;
  background: var(--accent);
  animation: cursor-blink 0.9s steps(2) infinite;
}

@keyframes cursor-blink {
  50% {
    opacity: 0;
  }
}

.citations-wrap {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.citations-toggle {
  align-self: flex-start;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 24px;
  padding: 0 9px;
  border-radius: 999px;
  border: 1px solid #c5dbf8;
  background: var(--accent-soft);
  color: var(--accent-text);
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.14s ease;
}

.citations-toggle:hover {
  background: #d3e4fa;
}

.citations-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.citation-card {
  padding: 8px 10px;
  border-radius: var(--radius-control);
  background: var(--bg-canvas);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.citation-head {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 11.5px;
}

.citation-doc {
  font-weight: 600;
  color: var(--text-primary);
}

.citation-score {
  margin-left: auto;
  font-size: 11px;
  color: var(--text-secondary);
}

.citation-content {
  font-size: 12px;
  line-height: 1.55;
  color: var(--text-secondary);
  white-space: pre-wrap;
  word-break: break-word;
}

.chat-composer-wrap {
  border-top: 1px solid var(--border-default);
  background: var(--bg-topbar);
}

.composer-kb-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 12px 0;
  flex-wrap: wrap;
}

.composer-kb-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-secondary);
  white-space: nowrap;
}

.kb-bar-icon {
  color: var(--accent);
}

.kb-select {
  width: auto;
  min-width: 170px;
  max-width: 280px;
  height: 26px;
  font-size: 12px;
}

.chat-composer {
  display: flex;
  align-items: flex-end;
  gap: 8px;
  padding: 8px 12px 10px;
}

.composer-input {
  min-height: 44px;
  max-height: 130px;
}

.composer-btn {
  height: 44px;
  padding: 0 16px;
}

.curate-dest {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 11px 12px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.confirm-text {
  margin: 0;
  font-size: 13px;
}

.msg-images-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}

.msg-img-thumb {
  padding: 0;
  width: 96px;
  height: 96px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.25);
  background: rgba(0, 0, 0, 0.08);
  cursor: zoom-in;
  display: flex;
  align-items: center;
  justify-content: center;
}

.msg-img-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.msg-img-loading {
  font-size: 11px;
  color: inherit;
  opacity: 0.75;
}

.pending-images-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 6px;
}

.pending-img-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 6px 2px 8px;
  border-radius: var(--radius-control);
  background: var(--accent-soft);
  color: var(--accent-text);
  font-size: 11.5px;
}

.pending-img-name {
  max-width: 160px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chip-rm {
  width: 18px;
  height: 18px;
}

.lightbox-dialog {
  position: relative;
  max-width: 90vw;
  max-height: 90vh;
  padding: 12px;
  border-radius: var(--radius-panel);
  background: var(--bg-surface);
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
}

.lightbox-close {
  position: absolute;
  top: 8px;
  right: 8px;
  background: rgba(255, 255, 255, 0.9);
}

.lightbox-img {
  display: block;
  max-width: 85vw;
  max-height: 82vh;
  object-fit: contain;
  border-radius: 6px;
}

@media (max-width: 960px) {
  .snippets-box {
    grid-template-columns: 1fr;
  }
  .chat-split {
    grid-template-columns: 190px minmax(0, 1fr);
  }
}
</style>
