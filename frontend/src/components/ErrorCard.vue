<script setup lang="ts">
import { computed, ref } from 'vue'
import { AlertCircle, Check, Copy, X } from 'lucide-vue-next'
import { copyToClipboard } from '@/lib/format'
import { FrontendError, type AppErrorPayload } from '@/lib/wails'

const props = withDefaults(
  defineProps<{
    error: FrontendError | AppErrorPayload | null
    dismissible?: boolean
  }>(),
  {
    dismissible: true,
  },
)

const emit = defineEmits<{
  dismiss: []
}>()

const copied = ref(false)

const userMessage = computed(() => {
  if (!props.error) return ''
  if (props.error instanceof FrontendError) return props.error.userMessage
  return props.error.user_message
})

const rawDetail = computed(() => {
  if (!props.error) return ''
  if (props.error instanceof FrontendError) return props.error.rawDetail
  return props.error.raw_detail
})

async function handleCopy(): Promise<void> {
  if (!rawDetail.value) return
  const ok = await copyToClipboard(rawDetail.value)
  if (ok) {
    copied.value = true
    window.setTimeout(() => {
      copied.value = false
    }, 1800)
  }
}
</script>

<template>
  <div v-if="error" class="error-card" role="alert">
    <AlertCircle :size="16" class="error-icon" />
    <div class="error-body">
      <div class="error-message">{{ userMessage }}</div>
      <details v-if="rawDetail" class="error-details">
        <summary>查看原始技术详情</summary>
        <div class="error-raw-wrap">
          <pre class="error-raw font-mono">{{ rawDetail }}</pre>
          <button
            type="button"
            class="btn btn-sm btn-secondary copy-btn"
            @click="handleCopy"
          >
            <Check v-if="copied" :size="12" />
            <Copy v-else :size="12" />
            <span>{{ copied ? '已复制' : '复制详情' }}</span>
          </button>
        </div>
      </details>
    </div>
    <button
      v-if="dismissible"
      type="button"
      class="btn btn-ghost btn-icon error-close"
      title="关闭提示"
      @click="emit('dismiss')"
    >
      <X :size="14" />
    </button>
  </div>
</template>

<style scoped>
.error-card {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 11px 13px;
  border-radius: var(--radius-control);
  background: var(--status-err-bg);
  border: 1px solid #f4c1c3;
  color: var(--status-err);
}

.error-icon {
  flex-shrink: 0;
  margin-top: 2px;
}

.error-body {
  flex: 1;
  min-width: 0;
}

.error-message {
  font-size: 13px;
  font-weight: 500;
  line-height: 1.5;
  color: #8f1d22;
}

.error-details {
  margin-top: 6px;
}

.error-details summary {
  cursor: pointer;
  font-size: 12px;
  color: var(--status-err);
  user-select: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.error-raw-wrap {
  position: relative;
  margin-top: 6px;
}

.error-raw {
  margin: 0;
  padding: 9px 11px;
  padding-right: 84px;
  border-radius: var(--radius-control);
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid #f0cfd1;
  color: var(--text-primary);
  font-size: 11.5px;
  line-height: 1.5;
  max-height: 180px;
  overflow: auto;
  white-space: pre-wrap;
  word-break: break-all;
}

.copy-btn {
  position: absolute;
  top: 6px;
  right: 6px;
}

.error-close {
  flex-shrink: 0;
  color: var(--status-err);
}

.error-close:hover:not(:disabled) {
  background: rgba(192, 38, 45, 0.08);
  color: var(--status-err);
}
</style>
