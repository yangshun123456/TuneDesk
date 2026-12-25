<script setup lang="ts">
import { computed } from 'vue'
import { Activity, ArrowUpRight, HardDrive } from 'lucide-vue-next'
import { formatTaskKind, routeForTaskKind } from '@/lib/format'
import { useAppStore, type WorkbenchRoute } from '@/stores/app'
import { useEnvStore } from '@/stores/env'
import { useTasksStore } from '@/stores/tasks'

const props = withDefaults(
  defineProps<{
    label?: string
    unit?: string
    usedGb?: number
    totalGb?: number
  }>(),
  {
    label: '',
    unit: 'GB',
    usedGb: undefined,
    totalGb: undefined,
  },
)

const emit = defineEmits<{
  navigate: [route: WorkbenchRoute]
}>()

const appStore = useAppStore()
const envStore = useEnvStore()
const tasksStore = useTasksStore()

const displayLabel = computed(() => {
  if (props.label) return props.label
  return envStore.isTorch ? '显存（VRAM）' : '统一内存'
})

const hasStaticTotalOnly = computed(
  () => props.totalGb !== undefined && props.usedGb === undefined,
)

const ratio = computed(() => {
  if (props.totalGb !== undefined && props.usedGb !== undefined) {
    return props.totalGb > 0 ? Math.min(1, props.usedGb / props.totalGb) : 0
  }
  return appStore.usedMemRatio
})

const pct = computed(() => Math.round(ratio.value * 100))

const tone = computed<'ok' | 'warn' | 'err'>(() => {
  if (ratio.value >= 0.9) return 'err'
  if (ratio.value >= 0.75) return 'warn'
  return 'ok'
})

const fillColorClass = computed(() => {
  if (tone.value === 'err') return 'err'
  if (tone.value === 'warn') return 'warn'
  return ''
})

function jumpToTask(): void {
  if (!tasksStore.activeTask) return
  emit('navigate', routeForTaskKind(tasksStore.activeTask.kind))
}
</script>

<template>
  <div class="meter-card no-drag">
    <div class="meter-head">
      <span class="meter-title">{{ displayLabel }}</span>
      <span v-if="!hasStaticTotalOnly" class="meter-pct tabular-nums" :class="tone">{{ pct }}%</span>
      <span v-else class="meter-pct tabular-nums">{{ totalGb?.toFixed(1) }} {{ unit }}</span>
    </div>
    <div v-if="!hasStaticTotalOnly" class="progress-track">
      <div
        class="progress-fill"
        :class="fillColorClass"
        :style="{ width: `${Math.max(2, Math.min(100, pct))}%` }"
      />
    </div>
    <div class="meter-sub tabular-nums">
      <span v-if="hasStaticTotalOnly">
        系统内存 {{ appStore.usedMemGB.toFixed(1) }} / {{ appStore.totalMemGB.toFixed(0) }} {{ unit }}
      </span>
      <span v-else-if="totalGb !== undefined && usedGb !== undefined && totalGb > 0">
        {{ usedGb.toFixed(1) }} / {{ totalGb.toFixed(0) }} {{ unit }}
      </span>
      <span v-else-if="appStore.totalMemGB > 0">
        {{ appStore.usedMemGB.toFixed(1) }} / {{ appStore.totalMemGB.toFixed(0) }} {{ unit }}
      </span>
      <span v-else>正在采集…</span>
      <span v-if="appStore.freeDiskGB > 0" class="disk-stat" title="产物盘剩余可用空间">
        <HardDrive :size="11" />
        {{ appStore.freeDiskGB.toFixed(0) }}G
      </span>
    </div>

    <button
      v-if="tasksStore.activeTask"
      type="button"
      class="active-task-pill"
      :title="`点击跳转至「${formatTaskKind(tasksStore.activeTask.kind)}」`"
      @click="jumpToTask"
    >
      <Activity :size="12" class="pill-icon" />
      <span class="pill-label">{{ formatTaskKind(tasksStore.activeTask.kind) }}</span>
      <ArrowUpRight :size="12" class="pill-arrow" />
    </button>
  </div>
</template>

<style scoped>
.meter-card {
  padding: 10px 11px;
  border-radius: var(--radius-panel);
  background: var(--bg-canvas);
  border: 1px solid var(--border-default);
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.meter-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11.5px;
}

.meter-title {
  font-weight: 500;
  color: var(--text-secondary);
}

.meter-pct {
  font-weight: 600;
  color: var(--accent-text);
}

.meter-pct.warn {
  color: var(--status-warn);
}

.meter-pct.err {
  color: var(--status-err);
}

.meter-sub {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11px;
  color: var(--text-secondary);
}

.disk-stat {
  display: inline-flex;
  align-items: center;
  gap: 3px;
}

.active-task-pill {
  margin-top: 2px;
  width: 100%;
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 5px 7px;
  border-radius: 5px;
  border: 1px solid #c5dbf8;
  background: var(--accent-soft);
  color: var(--accent-text);
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  text-align: left;
}

.active-task-pill:hover {
  background: #d3e4fa;
}

.pill-icon {
  flex-shrink: 0;
}

.pill-label {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pill-arrow {
  flex-shrink: 0;
  opacity: 0.75;
}
</style>
