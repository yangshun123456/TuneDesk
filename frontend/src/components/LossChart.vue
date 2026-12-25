<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { formatLR } from '@/lib/format'
import type { MetricPoint } from '@/lib/wails'

const props = withDefaults(
  defineProps<{
    points: MetricPoint[]
    height?: number
  }>(),
  {
    height: 220,
  },
)

const containerEl = ref<HTMLDivElement | null>(null)
const width = ref(640)
const hoverIndex = ref<number | null>(null)

const padding = { top: 18, right: 20, bottom: 30, left: 48 }

let observer: ResizeObserver | null = null

onMounted(() => {
  if (!containerEl.value) return
  const update = () => {
    if (!containerEl.value) return
    width.value = Math.max(280, Math.floor(containerEl.value.clientWidth))
  }
  update()
  observer = new ResizeObserver(update)
  observer.observe(containerEl.value)
})

onUnmounted(() => {
  if (observer) {
    observer.disconnect()
    observer = null
  }
})

const validPoints = computed(() =>
  props.points
    .filter((pt) => Number.isFinite(pt.loss) && Number.isFinite(pt.step))
    .slice()
    .sort((a, b) => a.step - b.step || (a.split === 'train' ? -1 : 1)),
)

const trainPoints = computed(() => validPoints.value.filter((pt) => pt.split !== 'val'))
const valPoints = computed(() => validPoints.value.filter((pt) => pt.split === 'val'))

const plotWidth = computed(() => Math.max(40, width.value - padding.left - padding.right))
const plotHeight = computed(() => Math.max(40, props.height - padding.top - padding.bottom))

const bounds = computed(() => {
  if (validPoints.value.length === 0) {
    return { minStep: 0, maxStep: 100, minLoss: 0, maxLoss: 4 }
  }
  let minStep = Infinity
  let maxStep = -Infinity
  let minLoss = Infinity
  let maxLoss = -Infinity
  for (const pt of validPoints.value) {
    if (pt.step < minStep) minStep = pt.step
    if (pt.step > maxStep) maxStep = pt.step
    if (pt.loss < minLoss) minLoss = pt.loss
    if (pt.loss > maxLoss) maxLoss = pt.loss
  }
  if (minStep === maxStep) {
    maxStep = minStep + 10
  }
  const span = Math.max(0.1, maxLoss - minLoss)
  const paddedMin = Math.max(0, minLoss - span * 0.12)
  const paddedMax = maxLoss + span * 0.12
  return {
    minStep,
    maxStep,
    minLoss: paddedMin,
    maxLoss: paddedMax <= paddedMin ? paddedMin + 1 : paddedMax,
  }
})

function xOf(step: number): number {
  const { minStep, maxStep } = bounds.value
  return padding.left + ((step - minStep) / (maxStep - minStep)) * plotWidth.value
}

function yOf(loss: number): number {
  const { minLoss, maxLoss } = bounds.value
  return padding.top + (1 - (loss - minLoss) / (maxLoss - minLoss)) * plotHeight.value
}

function toPolyline(list: MetricPoint[]): string {
  return list.map((pt) => `${xOf(pt.step).toFixed(1)},${yOf(pt.loss).toFixed(1)}`).join(' ')
}

const trainLine = computed(() => toPolyline(trainPoints.value))
const valLine = computed(() => toPolyline(valPoints.value))

const yTicks = computed(() => {
  const ticks: number[] = []
  const { minLoss, maxLoss } = bounds.value
  const steps = 4
  for (let i = 0; i <= steps; i++) {
    ticks.push(minLoss + ((maxLoss - minLoss) * i) / steps)
  }
  return ticks
})

const xTicks = computed(() => {
  const { minStep, maxStep } = bounds.value
  const count = width.value < 420 ? 3 : 5
  const ticks: number[] = []
  for (let i = 0; i <= count; i++) {
    const val = Math.round(minStep + ((maxStep - minStep) * i) / count)
    if (ticks[ticks.length - 1] !== val) {
      ticks.push(val)
    }
  }
  return ticks
})

const hoveredPoint = computed<MetricPoint | null>(() => {
  if (hoverIndex.value === null) return null
  return validPoints.value[hoverIndex.value] ?? null
})

function formatPerplexity(loss: number): string {
  if (!Number.isFinite(loss) || loss < 0) return '—'
  if (loss > 9.2) return '>10000'
  const ppl = Math.exp(loss)
  return ppl >= 100 ? `≈ ${Math.round(ppl)}` : `≈ ${ppl.toFixed(1)}`
}

function describeLossLevel(loss: number): string {
  if (!Number.isFinite(loss)) return ''
  if (loss > 3.0) return '未学透 / 风格差异大'
  if (loss >= 2.0) return '开放问答正常区间'
  if (loss >= 1.0) return '表达较集中 / 拟合较好'
  if (loss >= 0.5) return '高度贴合训练集'
  return '留意背题过拟合'
}

const tooltipStyle = computed(() => {
  const pt = hoveredPoint.value
  if (!pt) return {}
  const x = xOf(pt.step)
  const nearRight = x > width.value - 210
  return {
    left: nearRight ? `${Math.max(8, x - 200)}px` : `${x + 12}px`,
    top: `${Math.max(8, Math.min(props.height - 132, yOf(pt.loss) - 24))}px`,
  }
})

function handleMouseMove(ev: MouseEvent): void {
  if (validPoints.value.length === 0) return
  const rect = (ev.currentTarget as SVGSVGElement).getBoundingClientRect()
  const mx = ev.clientX - rect.left
  const my = ev.clientY - rect.top
  let bestIdx = 0
  let bestDist = Infinity
  for (let i = 0; i < validPoints.value.length; i++) {
    const pt = validPoints.value[i]
    const dx = Math.abs(xOf(pt.step) - mx)
    const dy = Math.abs(yOf(pt.loss) - my) * 0.35
    const dist = dx + dy
    if (dist < bestDist) {
      bestDist = dist
      bestIdx = i
    }
  }
  hoverIndex.value = bestIdx
}

function handleMouseLeave(): void {
  hoverIndex.value = null
}
</script>

<template>
  <div ref="containerEl" class="loss-chart-wrap" :style="{ height: `${height}px` }">
    <div v-if="validPoints.length === 0" class="chart-empty">
      <span>暂无 Loss 曲线数据，启动训练后将实时绘制训练与验证损失。</span>
    </div>
    <template v-else>
      <div class="chart-legend">
        <span class="legend-item" title="训练集（练习题）上的误差，括号内为已记录的数据点数">
          <span class="legend-swatch train" />
          训练损失 ({{ trainPoints.length }})
        </span>
        <span class="legend-item" title="验证集（未参与训练的模拟考）上的误差，选模型主要看它；括号内为已记录的数据点数">
          <span class="legend-swatch val" />
          验证损失 ({{ valPoints.length }})
        </span>
      </div>
      <svg
        :width="width"
        :height="height"
        :viewBox="`0 0 ${width} ${height}`"
        class="chart-svg"
        @mousemove="handleMouseMove"
        @mouseleave="handleMouseLeave"
      >
        <g>
          <line
            v-for="tick in yTicks"
            :key="`gy-${tick}`"
            :x1="padding.left"
            :x2="width - padding.right"
            :y1="yOf(tick)"
            :y2="yOf(tick)"
            stroke="#e8ecf2"
            stroke-width="1"
            stroke-dasharray="3 3"
          />
          <text
            v-for="tick in yTicks"
            :key="`ty-${tick}`"
            :x="padding.left - 8"
            :y="yOf(tick) + 4"
            text-anchor="end"
            class="axis-label tabular-nums"
          >
            {{ tick.toFixed(tick >= 10 ? 1 : 2) }}
          </text>
        </g>

        <g>
          <line
            :x1="padding.left"
            :x2="width - padding.right"
            :y1="height - padding.bottom"
            :y2="height - padding.bottom"
            stroke="#d8dee8"
            stroke-width="1"
          />
          <text
            v-for="tick in xTicks"
            :key="`tx-${tick}`"
            :x="xOf(tick)"
            :y="height - 10"
            text-anchor="middle"
            class="axis-label tabular-nums"
          >
            {{ tick }}
          </text>
        </g>

        <polyline
          v-if="trainPoints.length > 1"
          :points="trainLine"
          fill="none"
          stroke="#0a66d6"
          stroke-width="2"
          stroke-linejoin="round"
          stroke-linecap="round"
        />
        <circle
          v-if="trainPoints.length === 1"
          :cx="xOf(trainPoints[0].step)"
          :cy="yOf(trainPoints[0].loss)"
          r="3.5"
          fill="#0a66d6"
        />

        <polyline
          v-if="valPoints.length > 1"
          :points="valLine"
          fill="none"
          stroke="#8a97ab"
          stroke-width="1.8"
          stroke-dasharray="5 4"
          stroke-linejoin="round"
          stroke-linecap="round"
        />
        <circle
          v-for="pt in valPoints"
          :key="`vp-${pt.step}-${pt.loss}`"
          :cx="xOf(pt.step)"
          :cy="yOf(pt.loss)"
          r="3"
          fill="#ffffff"
          stroke="#8a97ab"
          stroke-width="1.6"
        />

        <g v-if="hoveredPoint">
          <line
            :x1="xOf(hoveredPoint.step)"
            :x2="xOf(hoveredPoint.step)"
            :y1="padding.top"
            :y2="height - padding.bottom"
            stroke="#b6c2d3"
            stroke-width="1"
            stroke-dasharray="3 2"
          />
          <circle
            :cx="xOf(hoveredPoint.step)"
            :cy="yOf(hoveredPoint.loss)"
            r="4.5"
            :fill="hoveredPoint.split === 'val' ? '#8a97ab' : '#0a66d6'"
            stroke="#ffffff"
            stroke-width="2"
          />
        </g>
      </svg>

      <div v-if="hoveredPoint" class="chart-tooltip tabular-nums" :style="tooltipStyle">
        <div class="tooltip-head">
          <span>步数 {{ hoveredPoint.step }}</span>
          <span
            class="badge"
            :class="hoveredPoint.split === 'val' ? 'badge-neutral' : 'badge-accent'"
          >
            {{ hoveredPoint.split === 'val' ? '验证' : '训练' }}
          </span>
        </div>
        <div class="tooltip-row">
          <span class="tooltip-label">损失值</span>
          <span class="tooltip-val">{{ hoveredPoint.loss.toFixed(4) }}</span>
        </div>
        <div class="tooltip-row">
          <span class="tooltip-label">困惑度</span>
          <span class="tooltip-val">{{ formatPerplexity(hoveredPoint.loss) }} 词</span>
        </div>
        <div class="tooltip-hint">{{ describeLossLevel(hoveredPoint.loss) }}</div>
        <div v-if="hoveredPoint.lr > 0" class="tooltip-row">
          <span class="tooltip-label">学习率</span>
          <span class="tooltip-val">{{ formatLR(hoveredPoint.lr) }}</span>
        </div>
        <div v-if="hoveredPoint.tok_per_sec > 0" class="tooltip-row">
          <span class="tooltip-label">速度</span>
          <span class="tooltip-val">{{ hoveredPoint.tok_per_sec.toFixed(0) }} tok/s</span>
        </div>
        <div v-if="hoveredPoint.peak_mem_gb > 0" class="tooltip-row">
          <span class="tooltip-label">峰值内存</span>
          <span class="tooltip-val">{{ hoveredPoint.peak_mem_gb.toFixed(2) }} GB</span>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.loss-chart-wrap {
  position: relative;
  width: 100%;
  border: 1px solid var(--border-default);
  border-radius: var(--radius-panel);
  background: var(--bg-canvas);
  overflow: hidden;
}

.chart-empty {
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  font-size: 12.5px;
  color: var(--text-secondary);
  text-align: center;
}

.chart-legend {
  position: absolute;
  top: 8px;
  right: 16px;
  display: inline-flex;
  align-items: center;
  gap: 12px;
  font-size: 11px;
  color: var(--text-secondary);
  pointer-events: none;
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  pointer-events: auto;
  cursor: help;
}

.legend-swatch {
  display: inline-block;
  width: 16px;
  height: 0;
}

.legend-swatch.train {
  border-top: 2px solid #0a66d6;
}

.legend-swatch.val {
  border-top: 2px dashed #8a97ab;
}

.chart-svg {
  display: block;
  cursor: crosshair;
}

.axis-label {
  fill: var(--text-secondary);
  font-size: 10.5px;
}

.chart-tooltip {
  position: absolute;
  z-index: 5;
  width: 188px;
  padding: 8px 10px;
  border-radius: var(--radius-control);
  background: rgba(255, 255, 255, 0.96);
  border: 1px solid var(--border-default);
  box-shadow: 0 6px 18px rgba(18, 25, 36, 0.1);
  pointer-events: none;
  font-size: 11.5px;
}

.tooltip-hint {
  margin: 3px 0 4px;
  padding-top: 3px;
  border-top: 1px dashed var(--border-default);
  font-size: 10.5px;
  color: var(--accent-text);
}

.tooltip-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 5px;
  font-weight: 600;
  color: var(--text-primary);
}

.tooltip-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  line-height: 1.45;
}

.tooltip-label {
  color: var(--text-secondary);
}

.tooltip-val {
  color: var(--text-primary);
  font-weight: 500;
}
</style>
