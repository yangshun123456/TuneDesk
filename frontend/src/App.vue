<script setup lang="ts">
import { computed, onMounted, onUnmounted, provide, ref } from 'vue'
import { AlertCircle, CheckCircle2, Info, Maximize2, Minimize2, Sparkles, X } from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import MutexModal from '@/components/MutexModal.vue'
import OnboardingWizard from '@/components/OnboardingWizard.vue'
import Sidebar from '@/components/Sidebar.vue'
import { formatTaskKind } from '@/lib/format'
import { isWindowMaximised, toggleWindowMaximise, type ActiveTaskInfo } from '@/lib/wails'
import {
  WORKBENCH_KEY,
  type ExportIntent,
  type ToastTone,
  type TrainIntent,
} from '@/lib/workbench'
import { useAppStore, type WorkbenchRoute } from '@/stores/app'
import { useChatStore } from '@/stores/chat'
import { useDatasetsStore } from '@/stores/datasets'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'
import { useTasksStore } from '@/stores/tasks'
import { useTrainStore } from '@/stores/train'
import AdaptersView from '@/views/AdaptersView.vue'
import ApiChatView from '@/views/ApiChatView.vue'
import DatasetsView from '@/views/DatasetsView.vue'
import ExportView from '@/views/ExportView.vue'
import KnowledgeView from '@/views/KnowledgeView.vue'
import ModelsView from '@/views/ModelsView.vue'
import SettingsView from '@/views/SettingsView.vue'
import TrainView from '@/views/TrainView.vue'
import VoiceView from '@/views/VoiceView.vue'

interface ToastItem {
  id: number
  message: string
  tone: ToastTone
}

const appStore = useAppStore()
const envStore = useEnvStore()
const tasksStore = useTasksStore()
const modelsStore = useModelsStore()
const datasetsStore = useDatasetsStore()
const trainStore = useTrainStore()
const chatStore = useChatStore()

const bootstrapped = ref(false)
const wizardDismissed = ref(false)
const manualOnboarding = ref(false)
const windowMaximised = ref(false)
let maxSyncTimer: number | undefined

async function syncWindowMaximised(): Promise<void> {
  try {
    windowMaximised.value = await isWindowMaximised()
  } catch {
    // 忽略窗口状态查询异常
  }
}

function handleToggleMaximise(): void {
  toggleWindowMaximise()
  if (maxSyncTimer !== undefined) {
    window.clearTimeout(maxSyncTimer)
  }
  maxSyncTimer = window.setTimeout(() => {
    void syncWindowMaximised()
  }, 160)
}

function handleTopbarDblClick(event: MouseEvent): void {
  const target = event.target as HTMLElement | null
  if (target?.closest('.no-drag, button, a, input, select, textarea')) return
  handleToggleMaximise()
}

// 跨页跳转预填意图
const pendingTrainIntent = ref<TrainIntent | null>(null)
const pendingExportIntent = ref<ExportIntent | null>(null)

// 全局互斥冲突弹窗
const conflictOpen = ref(false)
const conflictTask = ref<ActiveTaskInfo | null>(null)
const conflictBusy = ref(false)
let conflictRetry: (() => Promise<void>) | null = null

// 轻提示队列
const toasts = ref<ToastItem[]>([])
let toastSeq = 0
const toastTimers = new Set<number>()

function notify(message: string, tone: ToastTone = 'info'): void {
  const id = ++toastSeq
  toasts.value = [...toasts.value.slice(-3), { id, message, tone }]
  const timer = window.setTimeout(() => {
    toastTimers.delete(timer)
    toasts.value = toasts.value.filter((t) => t.id !== id)
  }, 3000)
  toastTimers.add(timer)
}

function dismissToast(id: number): void {
  toasts.value = toasts.value.filter((t) => t.id !== id)
}

function resolveConflict(active: ActiveTaskInfo, retry: () => Promise<void>): void {
  conflictTask.value = active
  conflictRetry = retry
  conflictOpen.value = true
}

function cancelConflict(): void {
  if (conflictBusy.value) return
  conflictOpen.value = false
  conflictTask.value = null
  conflictRetry = null
}

async function confirmConflict(): Promise<void> {
  if (!conflictRetry) {
    cancelConflict()
    return
  }
  conflictBusy.value = true
  try {
    const ok = await tasksStore.stopActive()
    if (!ok) {
      notify('未能停止当前任务，请稍后重试', 'err')
      return
    }
    const fn = conflictRetry
    conflictOpen.value = false
    conflictTask.value = null
    conflictRetry = null
    await fn()
  } finally {
    conflictBusy.value = false
  }
}

function handleNavigate(route: WorkbenchRoute): void {
  if (route === 'home') {
    appStore.setRoute('models')
  } else if (route === 'server') {
    appStore.setRoute('chat')
  } else {
    appStore.setRoute(route)
  }
}

function openTrainWith(intent: TrainIntent): void {
  pendingTrainIntent.value = intent
  appStore.setRoute('train')
}

function openExportWith(intent: ExportIntent): void {
  pendingExportIntent.value = intent
  appStore.setRoute('export')
}

function consumeTrainIntent(): TrainIntent | null {
  const val = pendingTrainIntent.value
  pendingTrainIntent.value = null
  return val
}

function consumeExportIntent(): ExportIntent | null {
  const val = pendingExportIntent.value
  pendingExportIntent.value = null
  return val
}

function openOnboarding(): void {
  wizardDismissed.value = false
  manualOnboarding.value = true
}

provide(WORKBENCH_KEY, {
  notify,
  resolveConflict,
  openTrainWith,
  openExportWith,
  consumeTrainIntent,
  consumeExportIntent,
  openOnboarding,
})

const showOnboarding = computed(() => {
  if (manualOnboarding.value) return true
  if (!bootstrapped.value || !appStore.wailsReady) return false
  if (wizardDismissed.value) return false
  const needDone = appStore.settings ? !appStore.settings.onboarding_done : false
  const archBad = envStore.status ? !envStore.archSupported : false
  const runtimeMissing = envStore.status ? !envStore.runtimeReady : false
  return needDone || archBad || runtimeMissing
})

const pageMeta = computed<{ title: string; subtitle: string }>(() => {
  const isTorch = envStore.isTorch
  switch (appStore.currentRoute) {
    case 'home':
    case 'models':
      return {
        title: '模型下载与库',
        subtitle: isTorch
          ? '本地模型扫描、推荐下载与 Hugging Face 模型管理'
          : '本地模型扫描、推荐下载与 HF 转 MLX 量化',
      }
    case 'datasets':
      return { title: '训练数据', subtitle: 'JSONL 逐行校验、切分、Token 分布分析与样本合并' }
    case 'kb':
      return { title: '知识库', subtitle: '本地文档切片导入、BM25 与语义向量混合检索（RRF）' }
    case 'voice':
      return { title: '语音工具', subtitle: '本地隔离运行 ASR 语音转文字（faster-whisper / Qwen3-ASR）与 TTS 文字转语音（Qwen3-TTS）' }
    case 'train':
      return { title: '微调训练', subtitle: '显存估算预警、超参数预设、实时 Loss 曲线与续训' }
    case 'adapters':
      return {
        title: 'LoRA 管理',
        subtitle: isTorch
          ? '检查点维护、基座 vs LoRA 同屏对比与权重融合（PEFT）'
          : '检查点维护、基座 vs LoRA 同屏对比与权重融合',
      }
    case 'export':
      return {
        title: '导出 GGUF',
        subtitle: isTorch
          ? 'llama.cpp 转换量化、空间预检与 Ollama Modelfile 生成'
          : '自动链路判定、空间预检与 Ollama Modelfile 生成',
      }
    case 'server':
    case 'chat':
      return {
        title: 'API 与聊天',
        subtitle: isTorch
          ? '本地 OpenAI 兼容服务（Transformers / llama-server）、流式对话与样本回流'
          : '本地 OpenAI 兼容服务、流式对话与样本回流修正',
      }
    case 'settings':
      return {
        title: '环境设置',
        subtitle: isTorch
          ? 'GPU 档位、独立 venv、PyTorch 源、llama-server 与诊断导出'
          : '硬件检测、双独立 venv、镜像源、Token 与诊断导出',
      }
    default:
      return {
        title: '模型下载与库',
        subtitle: isTorch
          ? 'Windows 本地大模型微调工作台'
          : 'Apple Silicon 本地大模型微调工作台',
      }
  }
})

function handleOnboardingDone(): void {
  manualOnboarding.value = false
  wizardDismissed.value = true
  notify('环境准备完成，欢迎使用 TuneDesk', 'ok')
}

function handleOnboardingSkip(): void {
  manualOnboarding.value = false
  wizardDismissed.value = true
}

onMounted(async () => {
  appStore.setRoute('models')
  window.addEventListener('resize', syncWindowMaximised)
  await appStore.init()
  void syncWindowMaximised()
  if (appStore.error?.code === 'init_failed') {
    bootstrapped.value = true
    return
  }
  await Promise.all([
    envStore.detect(),
    tasksStore.init(),
    modelsStore.init(),
    datasetsStore.loadDatasets(),
    trainStore.init(),
    chatStore.init(),
  ])
  bootstrapped.value = true
})

onUnmounted(() => {
  window.removeEventListener('resize', syncWindowMaximised)
  if (maxSyncTimer !== undefined) {
    window.clearTimeout(maxSyncTimer)
  }
  appStore.dispose()
  tasksStore.dispose()
  modelsStore.dispose()
  trainStore.dispose()
  chatStore.dispose()
  for (const timer of toastTimers) {
    window.clearTimeout(timer)
  }
  toastTimers.clear()
})
</script>

<template>
  <div class="app-shell">
    <Sidebar
      :current-route="appStore.currentRoute"
      @navigate="handleNavigate"
      @open-onboarding="openOnboarding"
    />

    <main class="workspace">
      <header class="topbar drag-region" @dblclick="handleTopbarDblClick">
        <div class="topbar-heading">
          <h1 class="topbar-title">{{ pageMeta.title }}</h1>
          <span class="topbar-sub">{{ pageMeta.subtitle }}</span>
        </div>

        <div class="topbar-actions no-drag">
          <span v-if="tasksStore.activeTask" class="badge badge-accent">
            运行中：{{ formatTaskKind(tasksStore.activeTask.kind) }}
          </span>
          <button
            v-if="appStore.wailsReady && !envStore.runtimeReady"
            type="button"
            class="btn btn-sm btn-soft"
            @click="openOnboarding"
          >
            <Sparkles :size="12" />
            <span>启动向导</span>
          </button>
          <span class="topbar-version tabular-nums">v{{ appStore.version }}</span>
          <button
            type="button"
            class="btn btn-ghost btn-icon topbar-win-btn"
            :title="windowMaximised ? '还原窗口' : '最大化窗口'"
            :aria-label="windowMaximised ? '还原窗口' : '最大化窗口'"
            @click="handleToggleMaximise"
          >
            <Minimize2 v-if="windowMaximised" :size="13" />
            <Maximize2 v-else :size="13" />
          </button>
        </div>
      </header>

      <section class="canvas">
        <div v-if="!appStore.wailsReady" class="banner banner-warn canvas-alert">
          <AlertCircle :size="15" class="banner-icon" />
          <div class="banner-content">
            当前未连接 Wails 桌面后端，仅用于界面预览。请通过桌面客户端启动以调用本地模型与训练功能。
          </div>
        </div>

        <ErrorCard
          v-if="appStore.error"
          :error="appStore.error"
          class="canvas-alert"
          @dismiss="appStore.clearError()"
        />

        <ErrorCard
          v-if="tasksStore.error"
          :error="tasksStore.error"
          class="canvas-alert"
          @dismiss="tasksStore.clearError()"
        />

        <ModelsView v-if="appStore.currentRoute === 'home' || appStore.currentRoute === 'models'" />
        <DatasetsView v-else-if="appStore.currentRoute === 'datasets'" />
        <KnowledgeView v-else-if="appStore.currentRoute === 'kb'" />
        <VoiceView v-else-if="appStore.currentRoute === 'voice'" />
        <TrainView v-else-if="appStore.currentRoute === 'train'" />
        <AdaptersView v-else-if="appStore.currentRoute === 'adapters'" />
        <ExportView v-else-if="appStore.currentRoute === 'export'" />
        <ApiChatView
          v-else-if="appStore.currentRoute === 'chat' || appStore.currentRoute === 'server'"
        />
        <SettingsView v-else-if="appStore.currentRoute === 'settings'" />
      </section>
    </main>

    <MutexModal
      :open="conflictOpen"
      :active-task="conflictTask"
      :busy="conflictBusy"
      @cancel="cancelConflict"
      @confirm="confirmConflict"
    />

    <OnboardingWizard
      :open="showOnboarding"
      @completed="handleOnboardingDone"
      @skip="handleOnboardingSkip"
    />

    <div class="toast-container" aria-live="polite">
      <div v-for="t in toasts" :key="t.id" class="toast-item" :class="t.tone">
        <CheckCircle2 v-if="t.tone === 'ok'" :size="14" />
        <AlertCircle v-else-if="t.tone === 'err' || t.tone === 'warn'" :size="14" />
        <Info v-else :size="14" />
        <span>{{ t.message }}</span>
        <button type="button" class="btn btn-ghost btn-icon toast-close" @click="dismissToast(t.id)">
          <X :size="12" />
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  height: 100%;
  overflow: hidden;
  background: var(--bg-canvas);
}

.workspace {
  flex: 1;
  min-width: 0;
  height: 100%;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.topbar {
  height: 52px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 20px;
  background: var(--bg-topbar);
  border-bottom: 1px solid var(--border-default);
  user-select: none;
}

.topbar-heading {
  display: flex;
  align-items: baseline;
  gap: 10px;
  min-width: 0;
}

.topbar-title {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
}

.topbar-sub {
  font-size: 12px;
  color: var(--text-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.topbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.topbar-version {
  padding: 2px 8px;
  border-radius: var(--radius-control);
  background: var(--accent-soft);
  color: var(--accent-text);
  font-size: 11.5px;
  font-weight: 600;
}

.canvas {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 18px 20px 24px;
  background: var(--bg-canvas);
}

.canvas-alert {
  margin-bottom: 14px;
}

.toast-close {
  width: 20px;
  height: 20px;
  margin-left: 2px;
}

.topbar-win-btn {
  width: 26px;
  height: 26px;
}
</style>
