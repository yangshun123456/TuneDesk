<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { Check, Copy, Search, Trash2 } from 'lucide-vue-next'
import { copyToClipboard, formatLogClock } from '@/lib/format'
import type { LogLine } from '@/lib/wails'

const props = withDefaults(
  defineProps<{
    logs: LogLine[]
    title?: string
    emptyText?: string
    maxHeight?: string
    showClear?: boolean
  }>(),
  {
    title: '运行日志',
    emptyText: '暂无日志输出，启动任务后将实时显示。',
    maxHeight: '260px',
    showClear: false,
  },
)

const emit = defineEmits<{
  clear: []
}>()

const keyword = ref('')
const streamFilter = ref<'all' | 'stdout' | 'stderr'>('all')
const autoScroll = ref(true)
const copied = ref(false)
const scrollEl = ref<HTMLDivElement | null>(null)

const ANSI_RE = /\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]/g

function stripAnsi(text: string): string {
  return text.replace(ANSI_RE, '')
}

const filteredLogs = computed(() => {
  const kw = keyword.value.trim().toLowerCase()
  return props.logs
    .filter((entry) => streamFilter.value === 'all' || entry.stream === streamFilter.value)
    .map((entry) => ({ ...entry, line: stripAnsi(entry.line) }))
    .filter((entry) => !kw || entry.line.toLowerCase().includes(kw))
})

watch(
  () => [props.logs.length, filteredLogs.value.length],
  async () => {
    if (!autoScroll.value) return
    await nextTick()
    if (scrollEl.value) {
      scrollEl.value.scrollTop = scrollEl.value.scrollHeight
    }
  },
)

function handleScroll(): void {
  const el = scrollEl.value
  if (!el) return
  const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 36
  autoScroll.value = nearBottom
}

async function handleCopy(): Promise<void> {
  const text = filteredLogs.value
    .map((item) => {
      const clock = formatLogClock(item.timestamp)
      return `${clock ? `[${clock}] ` : ''}${item.stream === 'stderr' ? '[错误] ' : ''}${item.line}`
    })
    .join('\n')
  if (!text) return
  const ok = await copyToClipboard(text)
  if (ok) {
    copied.value = true
    window.setTimeout(() => {
      copied.value = false
    }, 1800)
  }
}
</script>

<template>
  <div class="log-panel">
    <div class="log-toolbar">
      <div class="log-toolbar-left">
        <span class="log-title">{{ title }}</span>
        <span class="badge badge-neutral tabular-nums">{{ filteredLogs.length }} 行</span>
      </div>
      <div class="log-toolbar-right">
        <div class="log-search">
          <Search :size="12" class="log-search-icon" />
          <input
            v-model="keyword"
            type="text"
            class="input input-sm log-search-input"
            placeholder="筛选日志关键词"
          />
        </div>
        <select v-model="streamFilter" class="select select-sm log-stream-select">
          <option value="all">全部输出</option>
          <option value="stdout">标准输出</option>
          <option value="stderr">错误输出</option>
        </select>
        <label class="checkbox-label log-auto-label">
          <input v-model="autoScroll" type="checkbox" />
          <span>自动滚动</span>
        </label>
        <button
          type="button"
          class="btn btn-sm btn-secondary"
          :disabled="filteredLogs.length === 0"
          @click="handleCopy"
        >
          <Check v-if="copied" :size="12" />
          <Copy v-else :size="12" />
          <span>{{ copied ? '已复制' : '复制' }}</span>
        </button>
        <button
          v-if="showClear"
          type="button"
          class="btn btn-sm btn-ghost"
          :disabled="logs.length === 0"
          title="清空当前显示日志"
          @click="emit('clear')"
        >
          <Trash2 :size="12" />
          <span>清空</span>
        </button>
      </div>
    </div>

    <div
      ref="scrollEl"
      class="log-body font-mono"
      :style="{ maxHeight }"
      @scroll="handleScroll"
    >
      <div v-if="filteredLogs.length === 0" class="log-empty">
        {{ logs.length === 0 ? emptyText : '没有匹配当前筛选条件的日志行。' }}
      </div>
      <div
        v-for="(entry, idx) in filteredLogs"
        :key="`${entry.timestamp}-${idx}`"
        class="log-line"
        :class="{ stderr: entry.stream === 'stderr' }"
      >
        <span class="log-time tabular-nums">{{ formatLogClock(entry.timestamp) }}</span>
        <span class="log-text">{{ entry.line }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.log-panel {
  border: 1px solid var(--border-default);
  border-radius: var(--radius-panel);
  overflow: hidden;
  background: var(--bg-canvas);
}

.log-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  background: var(--bg-topbar);
  border-bottom: 1px solid var(--border-default);
  flex-wrap: wrap;
}

.log-toolbar-left,
.log-toolbar-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.log-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.log-search {
  position: relative;
  width: 150px;
}

.log-search-icon {
  position: absolute;
  left: 8px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--text-secondary);
  pointer-events: none;
}

.log-search-input {
  padding-left: 26px;
}

.log-stream-select {
  width: 92px;
}

.log-auto-label {
  font-size: 12px;
  color: var(--text-secondary);
  padding: 0 2px;
}

.log-body {
  padding: 10px 12px;
  background: var(--bg-surface);
  overflow-y: auto;
  font-size: 11.5px;
  line-height: 1.55;
  min-height: 92px;
}

.log-empty {
  color: var(--text-secondary);
  font-family: var(--font-sans);
  font-size: 12px;
  padding: 20px 0;
  text-align: center;
}

.log-line {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  color: var(--text-primary);
}

.log-line.stderr {
  color: #a31f25;
}

.log-time {
  flex-shrink: 0;
  width: 58px;
  color: #8490a3;
  user-select: none;
}

.log-text {
  flex: 1;
  min-width: 0;
  white-space: pre-wrap;
  word-break: break-all;
}
</style>
