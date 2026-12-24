<script setup lang="ts">
import { computed } from 'vue'
import { AlertTriangle, Loader2, X } from 'lucide-vue-next'
import { formatTaskKind } from '@/lib/format'
import type { ActiveTaskInfo } from '@/lib/wails'

const props = withDefaults(
  defineProps<{
    open: boolean
    activeTask: ActiveTaskInfo | null
    busy?: boolean
  }>(),
  {
    busy: false,
  },
)

const emit = defineEmits<{
  cancel: []
  confirm: []
}>()

const isServe = computed(() => props.activeTask?.kind === 'serve')

const titleText = computed(() =>
  isServe.value ? '本地 API 服务正在运行' : '检测到其他重任务正在运行',
)

const confirmLabel = computed(() =>
  isServe.value ? '暂停当前 API 服务并继续' : '终止当前任务并切换',
)
</script>

<template>
  <div v-if="open && activeTask" class="modal-backdrop" @click.self="!busy && emit('cancel')">
    <div class="modal-dialog" role="dialog" aria-modal="true">
      <div class="modal-header">
        <div class="modal-title-wrap">
          <AlertTriangle :size="16" class="warn-icon" />
          <h3 class="modal-title">{{ titleText }}</h3>
        </div>
        <button
          type="button"
          class="btn btn-ghost btn-icon"
          :disabled="busy"
          @click="emit('cancel')"
        >
          <X :size="15" />
        </button>
      </div>
      <div class="modal-body">
        <p class="conflict-desc">
          <template v-if="isServe">
            启动新任务前，需要先暂停正在占用统一内存的本地 API 服务。暂停后可随时在「API 与聊天」页面重新开启。
          </template>
          <template v-else>
            受 Apple Silicon 统一内存限制，同一时刻仅允许运行一个重任务。继续将向当前任务发送终止信号，待其释放资源后自动继续你的操作。
          </template>
        </p>

        <div class="active-box">
          <div class="active-box-row">
            <span class="active-box-label">任务类型</span>
            <span class="badge badge-warn">{{ formatTaskKind(activeTask.kind) }}</span>
          </div>
          <div class="active-box-row">
            <span class="active-box-label">任务名称</span>
            <span class="active-box-val">{{ activeTask.title || '未命名任务' }}</span>
          </div>
          <div v-if="activeTask.message" class="active-box-row">
            <span class="active-box-label">当前状态</span>
            <span class="active-box-val secondary">{{ activeTask.message }}</span>
          </div>
        </div>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn btn-secondary" :disabled="busy" @click="emit('cancel')">
          取消
        </button>
        <button
          type="button"
          class="btn"
          :class="isServe ? 'btn-primary' : 'btn-danger-solid'"
          :disabled="busy"
          @click="emit('confirm')"
        >
          <Loader2 v-if="busy" :size="14" class="spin" />
          <span>{{ busy ? '正在处理…' : confirmLabel }}</span>
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.modal-title-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
}

.warn-icon {
  color: var(--status-warn);
}

.conflict-desc {
  margin: 0;
  font-size: 13px;
  line-height: 1.55;
  color: var(--text-primary);
}

.active-box {
  padding: 11px 13px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 7px;
  font-size: 12.5px;
}

.active-box-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.active-box-label {
  color: var(--text-secondary);
  flex-shrink: 0;
}

.active-box-val {
  color: var(--text-primary);
  font-weight: 500;
  text-align: right;
  word-break: break-all;
}

.active-box-val.secondary {
  font-weight: 400;
  color: var(--text-secondary);
}
</style>
