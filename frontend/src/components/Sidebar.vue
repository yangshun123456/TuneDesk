<script setup lang="ts">
import { computed, type Component } from 'vue'
import {
  AudioLines,
  BookOpen,
  Boxes,
  Database,
  FileDown,
  Flame,
  Layers,
  MessageSquareCode,
  Settings,
  Sparkles,
} from 'lucide-vue-next'
import appIcon from '@/assets/appicon.png'
import { formatProviderLabel } from '@/lib/format'
import MemoryMeter from './MemoryMeter.vue'
import { useAppStore, type WorkbenchRoute } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useModelsStore } from '@/stores/models'

const props = defineProps<{
  currentRoute: WorkbenchRoute
}>()

const emit = defineEmits<{
  navigate: [route: WorkbenchRoute]
  openOnboarding: []
}>()

const appStore = useAppStore()
const envStore = useEnvStore()
const modelsStore = useModelsStore()

interface NavItem {
  route: WorkbenchRoute
  label: string
  icon: Component
  badge?: number
}

const navItems = computed<NavItem[]>(() => [
  {
    route: 'models',
    label: '模型下载与库',
    icon: Boxes,
    badge: modelsStore.activeDownloads.length || undefined,
  },
  { route: 'datasets', label: '训练数据', icon: Database },
  { route: 'kb', label: '知识库', icon: BookOpen },
  { route: 'voice', label: '语音工具', icon: AudioLines },
  { route: 'train', label: '微调训练', icon: Flame },
  { route: 'adapters', label: 'LoRA 管理', icon: Layers },
  { route: 'export', label: '导出 GGUF', icon: FileDown },
  { route: 'chat', label: 'API 与聊天', icon: MessageSquareCode },
  { route: 'settings', label: '环境设置', icon: Settings },
])

function isActive(route: WorkbenchRoute): boolean {
  if (route === 'models' && props.currentRoute === 'home') return true
  if (route === 'chat' && props.currentRoute === 'server') return true
  return props.currentRoute === route
}

const brandSub = computed(() =>
  envStore.isTorch
    ? envStore.provider
      ? `Windows · ${formatProviderLabel(envStore.provider)}`
      : 'Windows Torch'
    : 'Apple Silicon',
)

const meterLabel = computed(() => {
  if (!envStore.isTorch) return '统一内存'
  return envStore.vramGB > 0 ? '显存（VRAM）' : '系统内存'
})
</script>

<template>
  <aside class="sidebar drag-region">
    <div class="brand">
      <img :src="appIcon" alt="TuneDesk" class="brand-mark-img" />
      <div class="brand-text">
        <span class="brand-name">TuneDesk</span>
        <span class="brand-sub">{{ brandSub }}</span>
      </div>
    </div>

    <nav class="nav-list no-drag" aria-label="主导航">
      <button
        v-for="item in navItems"
        :key="item.route"
        type="button"
        class="nav-item"
        :class="{ active: isActive(item.route) }"
        @click="emit('navigate', item.route)"
      >
        <component :is="item.icon" :size="15" class="nav-icon" />
        <span class="nav-label">{{ item.label }}</span>
        <span v-if="item.badge" class="nav-badge tabular-nums">{{ item.badge }}</span>
      </button>
    </nav>

    <div class="sidebar-footer no-drag">
      <button
        v-if="!envStore.runtimeReady"
        type="button"
        class="setup-hint-btn"
        @click="emit('openOnboarding')"
      >
        <Sparkles :size="12" />
        <span>{{ envStore.isTorch ? '配置训练运行环境' : '配置 MLX 运行环境' }}</span>
      </button>

      <MemoryMeter
        :label="meterLabel"
        unit="GB"
        :total-gb="envStore.isTorch && envStore.vramGB > 0 ? envStore.vramGB : undefined"
        @navigate="emit('navigate', $event)"
      />

      <div class="version-row">
        <span class="version-text tabular-nums">v{{ appStore.version }}</span>
        <span
          class="env-dot"
          :class="{ ready: envStore.runtimeReady }"
          :title="
            envStore.runtimeReady
              ? envStore.isTorch
                ? 'torch-venv 环境已就绪'
                : 'MLX 环境已就绪'
              : envStore.isTorch
                ? 'torch-venv 环境尚未就绪'
                : 'MLX 环境尚未就绪'
          "
        >
          {{ envStore.runtimeReady ? '环境就绪' : '待配置' }}
        </span>
      </div>
    </div>
  </aside>
</template>

<style scoped>
.sidebar {
  width: var(--sidebar-width);
  flex-shrink: 0;
  height: 100%;
  display: flex;
  flex-direction: column;
  padding: 38px 10px 12px;
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-default);
  user-select: none;
}

.brand {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 4px 8px 14px;
}

.brand-mark-img {
  width: 28px;
  height: 28px;
  border-radius: 7px;
  flex-shrink: 0;
  display: block;
  box-shadow: 0 1px 2px rgba(10, 42, 92, 0.16);
}

.brand-text {
  display: flex;
  flex-direction: column;
  line-height: 1.2;
}

.brand-name {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.brand-sub {
  font-size: 10.5px;
  color: var(--text-secondary);
}

.nav-list {
  display: flex;
  flex-direction: column;
  gap: 2px;
  flex: 1;
  overflow-y: auto;
}

.nav-item {
  width: 100%;
  height: 33px;
  padding: 0 9px;
  display: flex;
  align-items: center;
  gap: 8px;
  border: 0;
  border-radius: var(--radius-control);
  background: transparent;
  color: var(--text-primary);
  font-size: 13px;
  font-weight: 450;
  cursor: pointer;
  text-align: left;
  transition: background-color 0.12s ease, color 0.12s ease;
}

.nav-item:hover:not(.active) {
  background: rgba(28, 35, 45, 0.05);
}

.nav-item.active {
  background: var(--accent-soft);
  color: var(--accent-text);
  font-weight: 600;
}

.nav-icon {
  flex-shrink: 0;
  color: var(--text-secondary);
}

.nav-item.active .nav-icon {
  color: var(--accent-text);
}

.nav-label {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.nav-badge {
  padding: 1px 6px;
  border-radius: 999px;
  background: var(--accent);
  color: #ffffff;
  font-size: 10.5px;
  font-weight: 600;
}

.sidebar-footer {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 10px;
}

.setup-hint-btn {
  width: 100%;
  height: 28px;
  padding: 0 8px;
  border-radius: var(--radius-control);
  border: 1px solid #f4d88c;
  background: var(--status-warn-bg);
  color: var(--status-warn);
  font-size: 11.5px;
  font-weight: 500;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  cursor: pointer;
}

.setup-hint-btn:hover {
  background: #fdeaa8;
}

.version-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 4px;
  font-size: 11px;
  color: var(--text-secondary);
}

.env-dot {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: var(--status-warn);
}

.env-dot::before {
  content: '';
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

.env-dot.ready {
  color: var(--status-ok);
}
</style>
