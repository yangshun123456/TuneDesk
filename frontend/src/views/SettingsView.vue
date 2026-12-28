<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import {
  AlertTriangle,
  Download,
  FileArchive,
  FolderPlus,
  KeyRound,
  Loader2,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  X,
} from 'lucide-vue-next'
import ErrorCard from '@/components/ErrorCard.vue'
import LogPanel from '@/components/LogPanel.vue'
import {
  formatBytes,
  formatMemoryTier,
  formatProviderLabel,
  formatTokenSource,
  formatUVSource,
} from '@/lib/format'
import {
  EVENTS,
  onEvent,
  wailsApi,
  type LogLine,
  type Settings,
  type TaskLogEventPayload,
} from '@/lib/wails'
import { useWorkbench } from '@/lib/workbench'
import { useAppStore } from '@/stores/app'
import { useEnvStore } from '@/stores/env'

const appStore = useAppStore()
const envStore = useEnvStore()
const workbench = useWorkbench()

const form = ref<Settings>({
  hf_endpoint: 'https://hf-mirror.com',
  pypi_mirror: 'tsinghua',
  python_install_mirror: '',
  artifacts_root: '',
  hf_cache_dirs: [],
  custom_llama_cpp_dir: '',
  custom_uv_path: '',
  default_port: 8080,
  onboarding_done: true,
  preferred_provider: '',
  preferred_gpu_index: -1,
  experimental_qlora: false,
  pytorch_index_url: '',
})
const saving = ref(false)
const newToken = ref('')
const savingToken = ref(false)
const deleteTokenOpen = ref(false)
const installLogs = ref<LogLine[]>([])

const venvName = computed(() => (envStore.isTorch ? 'torch-venv' : 'mlx-venv'))
const isDirectML = computed(() => envStore.isTorch && envStore.provider === 'directml')
const showExperimentalQLoRA = computed(() => {
  if (!envStore.isTorch) return false
  const eff = (form.value.preferred_provider || envStore.provider || '').toLowerCase()
  return eff === 'xpu' || eff === 'rocm'
})
const hasDirectMLWarningInCaps = computed(() =>
  Boolean(envStore.capabilities?.warnings?.some((w) => w.includes('DirectML'))),
)

let unsubEnvLog: (() => void) | null = null

function syncFromStore(): void {
  const cfg = appStore.settings
  if (!cfg) return
  form.value = {
    hf_endpoint: cfg.hf_endpoint || 'https://hf-mirror.com',
    pypi_mirror: cfg.pypi_mirror === 'default' ? 'default' : 'tsinghua',
    python_install_mirror: cfg.python_install_mirror || '',
    artifacts_root: cfg.artifacts_root || '',
    hf_cache_dirs: Array.isArray(cfg.hf_cache_dirs) ? [...cfg.hf_cache_dirs] : [],
    custom_llama_cpp_dir: cfg.custom_llama_cpp_dir || '',
    custom_uv_path: cfg.custom_uv_path || '',
    default_port: cfg.default_port || 8080,
    onboarding_done: cfg.onboarding_done,
    preferred_provider: cfg.preferred_provider || '',
    preferred_gpu_index:
      typeof cfg.preferred_gpu_index === 'number' ? cfg.preferred_gpu_index : -1,
    experimental_qlora: Boolean(cfg.experimental_qlora),
    pytorch_index_url: cfg.pytorch_index_url || '',
  }
}

onMounted(async () => {
  unsubEnvLog = onEvent<TaskLogEventPayload>(EVENTS.TASK_LOG, (ev) => {
    if (ev.kind === 'env_install' && ev.payload) {
      installLogs.value = [...installLogs.value.slice(-1999), ev.payload]
    }
  })

  await Promise.all([
    appStore.loadSettings(),
    appStore.refreshTokenStatus(),
    envStore.detect(),
    handleScanCache(),
  ])
  syncFromStore()
})

onUnmounted(() => {
  if (unsubEnvLog) {
    unsubEnvLog()
    unsubEnvLog = null
  }
})

async function handleSaveSettings(): Promise<void> {
  saving.value = true
  try {
    const ok = await appStore.saveSettings({
      ...form.value,
      hf_endpoint: form.value.hf_endpoint.trim() || 'https://hf-mirror.com',
      pypi_mirror: form.value.pypi_mirror === 'default' ? 'default' : 'tsinghua',
      python_install_mirror: form.value.python_install_mirror.trim(),
      artifacts_root: form.value.artifacts_root.trim(),
      hf_cache_dirs: form.value.hf_cache_dirs.map((d) => d.trim()).filter(Boolean),
      custom_llama_cpp_dir: form.value.custom_llama_cpp_dir.trim(),
      custom_uv_path: form.value.custom_uv_path.trim(),
      default_port: Number(form.value.default_port) || 8080,
      preferred_provider: form.value.preferred_provider.trim(),
      preferred_gpu_index: Number(form.value.preferred_gpu_index),
      experimental_qlora: Boolean(form.value.experimental_qlora),
      pytorch_index_url: form.value.pytorch_index_url.trim(),
    })
    if (ok) {
      syncFromStore()
      await envStore.detect()
      workbench.notify('设置已保存并生效', 'ok')
    }
  } finally {
    saving.value = false
  }
}

async function handleInstallRuntime(upgrade: boolean): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installRuntime(form.value.pypi_mirror.trim(), upgrade)
  if (ok) {
    workbench.notify(
      envStore.isTorch
        ? upgrade
          ? 'torch-venv 依赖升级完成'
          : 'torch-venv 安装/重建完成'
        : upgrade
          ? 'mlx-lm 升级完成'
          : 'mlx-venv 安装/修复完成',
      'ok',
    )
  }
}

async function handleDownloadGGUFScript(): Promise<void> {
  const outPath = await envStore.downloadGGUFScript()
  if (outPath) {
    workbench.notify(`已下载 convert_hf_to_gguf.py：${outPath}`, 'ok')
  }
}

async function handleInstallGGUF(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installGGUF(
    form.value.pypi_mirror.trim(),
    envStore.status?.convert_script_path || '',
  )
  if (ok) {
    workbench.notify(
      envStore.isTorch ? 'torch-venv（GGUF 依赖）安装/修复完成' : 'gguf-venv 安装/修复完成',
      'ok',
    )
  }
}

async function handleInstallKB(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installKB(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('知识库组件 (kb-venv) 安装/修复完成', 'ok')
}

async function handleDownloadKBModel(): Promise<void> {
  if (!envStore.kbReady) {
    workbench.notify('请先安装 kb-venv 知识库组件后再下载语义向量模型', 'warn')
    return
  }
  installLogs.value = []
  const ok = await envStore.downloadKBModel()
  if (ok) {
    workbench.notify(`语义向量模型 ${envStore.status?.kb_model_name || 'BAAI/bge-small-zh-v1.5'} 下载完成`, 'ok')
  }
}

async function handleInstallASR(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installASR(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('语音识别环境 (asr-venv) 安装/修复完成', 'ok')
}

async function handleInstallVLM(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installVLM(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('识图模型环境 (vlm-venv) 安装/修复完成', 'ok')
}

async function handleInstallTorchPillow(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installTorchPillow(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('已为 torch-venv 补装 pillow 识图依赖', 'ok')
}

async function handleInstallMLXAudio(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installMLXAudio(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('Qwen MLX 语音环境 (mlx-audio-venv) 安装/修复完成', 'ok')
}

async function handleInstallQwenAudio(): Promise<void> {
  installLogs.value = []
  const ok = await envStore.installQwenAudio(form.value.pypi_mirror.trim())
  if (ok) workbench.notify('Qwen 语音环境 (qwen-audio-venv) 安装/重装完成', 'ok')
}

async function handleSaveToken(): Promise<void> {
  if (!newToken.value.trim()) {
    workbench.notify('请先输入 Hugging Face Token', 'warn')
    return
  }
  savingToken.value = true
  try {
    const ok = await appStore.setHFToken(newToken.value.trim())
    if (ok) {
      newToken.value = ''
      workbench.notify('HF Token 已安全保存', 'ok')
    }
  } finally {
    savingToken.value = false
  }
}

async function confirmDeleteToken(): Promise<void> {
  const ok = await appStore.deleteHFToken()
  if (ok) {
    deleteTokenOpen.value = false
    workbench.notify('已清除保存的 HF Token', 'ok')
  }
}

async function pickLlamaDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择 llama.cpp 目录')
    if (dir) form.value.custom_llama_cpp_dir = dir
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function pickUvPath(): Promise<void> {
  try {
    const file = await wailsApi.dialog.selectFile('选择 uv 可执行文件')
    if (file) form.value.custom_uv_path = file
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择文件失败', 'err')
  }
}

async function pickArtifactsRoot(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('选择产物根目录')
    if (dir) form.value.artifacts_root = dir
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '选择目录失败', 'err')
  }
}

async function addHFCacheDir(): Promise<void> {
  try {
    const dir = await wailsApi.dialog.selectDirectory('添加额外的 Hugging Face 缓存目录')
    if (dir && !form.value.hf_cache_dirs.includes(dir)) {
      form.value.hf_cache_dirs = [...form.value.hf_cache_dirs, dir]
    }
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '添加缓存目录失败', 'err')
  }
}

function removeHFCacheDir(idx: number): void {
  form.value.hf_cache_dirs = form.value.hf_cache_dirs.filter((_, i) => i !== idx)
}

const selectedCacheIDs = ref<string[]>([])
const cleanCacheOpen = ref(false)

const cacheItems = computed(() => envStore.cacheReport?.items ?? [])
const selectedCacheBytes = computed(() =>
  cacheItems.value
    .filter((item) => selectedCacheIDs.value.includes(item.id))
    .reduce((sum, item) => sum + (item.size_bytes || 0), 0),
)
const hasCleanableCache = computed(() => cacheItems.value.some((item) => item.item_count > 0 || item.size_bytes > 0))

async function handleScanCache(): Promise<void> {
  const report = await envStore.scanCache()
  if (report) {
    selectedCacheIDs.value = report.items
      .filter((item) => item.safe && (item.item_count > 0 || item.size_bytes > 0))
      .map((item) => item.id)
  }
}

function toggleCacheID(id: string): void {
  if (selectedCacheIDs.value.includes(id)) {
    selectedCacheIDs.value = selectedCacheIDs.value.filter((x) => x !== id)
  } else {
    selectedCacheIDs.value = [...selectedCacheIDs.value, id]
  }
}

async function confirmCleanCache(): Promise<void> {
  cleanCacheOpen.value = false
  if (selectedCacheIDs.value.length === 0) return
  const res = await envStore.cleanCache(selectedCacheIDs.value)
  if (!res) return
  selectedCacheIDs.value = (envStore.cacheReport?.items ?? [])
    .filter((item) => item.safe && (item.item_count > 0 || item.size_bytes > 0))
    .map((item) => item.id)
  await envStore.detect()
  if (res.warnings && res.warnings.length > 0) {
    workbench.notify(
      `已释放 ${formatBytes(res.freed_bytes)}（部分项有提示：${res.warnings[0]}）`,
      'warn',
    )
  } else {
    workbench.notify(`清理完成，共释放 ${formatBytes(res.freed_bytes)}`, 'ok')
  }
}

async function handleExportDiagnostics(): Promise<void> {
  try {
    const dest = await wailsApi.dialog.saveFile(
      '导出脱敏诊断包',
      `mlx-workbench-diagnostics-${new Date().toISOString().slice(0, 10)}.zip`,
      ['*.zip'],
    )
    if (!dest) return
    const ok = await envStore.exportDiagnostics(dest)
    if (ok) workbench.notify('已导出脱敏诊断包（不含任何密钥与 Token）', 'ok')
  } catch (err) {
    workbench.notify(err instanceof Error ? err.message : '导出诊断包失败', 'err')
  }
}
</script>

<template>
  <div class="page-stack">
    <ErrorCard :error="envStore.error" @dismiss="envStore.clearError()" />
    <ErrorCard :error="appStore.error" @dismiss="appStore.clearError()" />

    <!-- 硬件概览 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">硬件与系统概览</h3>
          <p class="section-sub">
            {{
              envStore.isTorch
                ? 'Windows GPU 计算后端、显存（VRAM）与磁盘空间状态'
                : 'Apple Silicon 统一内存与磁盘空间状态'
            }}
          </p>
        </div>
        <button
          type="button"
          class="btn btn-sm btn-secondary"
          :disabled="envStore.detecting"
          @click="envStore.detect()"
        >
          <RefreshCw :size="13" :class="{ spin: envStore.detecting }" />
          <span>重新检测</span>
        </button>
      </div>
      <div class="panel-body form-stack">
        <div v-if="envStore.providerMismatch" class="banner banner-warn">
          <AlertTriangle :size="15" class="banner-icon" />
          <div class="banner-content">
            <strong>检测到计算后端与已安装环境不一致</strong>
            <div>
              当前目标后端为 {{ formatProviderLabel(envStore.provider) }}，已安装的
              <code>{{ venvName }}</code> 为 {{ formatProviderLabel(envStore.status?.installed_provider || '') }}。
              请点击下方「重建 {{ venvName }}」重新安装对应版本。
            </div>
          </div>
        </div>

        <div v-if="isDirectML && !hasDirectMLWarningInCaps" class="banner banner-warn">
          <AlertTriangle :size="15" class="banner-icon" />
          <div class="banner-content">
            <strong>DirectML 风险提示</strong>
            <div>
              建议 0.5B–3B 小模型 LoRA，速度较慢；不支持 bitsandbytes QLoRA，且不代表官方 Windows ROCm 支持。
            </div>
          </div>
        </div>

        <div
          v-for="w in envStore.isTorch ? envStore.capabilities?.warnings || [] : []"
          :key="w"
          class="banner banner-warn"
        >
          <AlertTriangle :size="15" class="banner-icon" />
          <div class="banner-content">{{ w }}</div>
        </div>

        <div class="kpi-strip">
          <div class="kpi-card">
            <div class="kpi-label">{{ envStore.isTorch ? '当前 GPU / 芯片' : '芯片与架构' }}</div>
            <div class="kpi-value kpi-sm">
              {{
                envStore.isTorch
                  ? envStore.status?.selected_gpu?.name || envStore.status?.chip_name || '—'
                  : envStore.status?.chip_name || '—'
              }}
            </div>
            <div class="kpi-sub">
              {{ envStore.status?.arch || '—' }} ·
              {{ envStore.archSupported ? '受支持' : '不受支持' }}
              <template v-if="envStore.isTorch && envStore.status?.os_version">
                · {{ envStore.status.os_version }}
              </template>
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">
              {{ envStore.isTorch ? (envStore.vramGB > 0 ? '显存（VRAM）' : '系统内存') : '统一内存' }}
            </div>
            <div class="kpi-value">
              <template v-if="envStore.isTorch && envStore.vramGB > 0">
                {{ envStore.vramGB.toFixed(1) }} GB
              </template>
              <template v-else>
                {{ envStore.status ? `${envStore.status.total_mem_gb.toFixed(0)} GB` : '—' }}
              </template>
            </div>
            <div class="kpi-sub">
              <template v-if="envStore.isTorch && envStore.vramGB > 0">
                {{
                  envStore.status?.selected_gpu?.vram_uncertain
                    ? '显存容量为系统估算值'
                    : `系统内存 ${envStore.status?.total_mem_gb.toFixed(0) || '—'} GB`
                }}
              </template>
              <template v-else>
                {{ envStore.status ? formatMemoryTier(envStore.status.memory_tier) : '—' }}
              </template>
            </div>
          </div>
          <div v-if="envStore.isTorch" class="kpi-card">
            <div class="kpi-label">计算后端（Provider）</div>
            <div class="kpi-value kpi-sm">
              {{ formatProviderLabel(envStore.provider) }}
            </div>
            <div class="kpi-sub">
              {{ envStore.status?.selected_gpu?.driver_version ? `驱动 ${envStore.status.selected_gpu.driver_version}` : '自动匹配' }}
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">产物盘剩余空间</div>
            <div class="kpi-value">
              {{ envStore.status ? `${envStore.status.free_disk_gb.toFixed(1)} GB` : '—' }}
            </div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">uv 管理器来源</div>
            <div class="kpi-value kpi-sm">
              {{ envStore.status ? formatUVSource(envStore.status.uv_source) : '—' }}
            </div>
            <div class="path-text">{{ envStore.status?.uv_path || '未检测到' }}</div>
          </div>
        </div>
      </div>
    </section>

    <!-- Windows GPU 与计算后端设置 -->
    <section v-if="envStore.isTorch" class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">GPU 设备与计算后端配置</h3>
          <p class="section-sub">保存后会自动重新检测；切换计算后端后需在下方重建 torch-venv</p>
        </div>
        <button type="button" class="btn btn-primary" :disabled="saving" @click="handleSaveSettings">
          <Loader2 v-if="saving" :size="14" class="spin" />
          <Save v-else :size="14" />
          <span>{{ saving ? '保存中…' : '保存后端设置' }}</span>
        </button>
      </div>
      <div class="panel-body form-stack">
        <div class="form-grid-2">
          <div class="form-field">
            <label class="field-label">首选计算后端（preferred_provider）</label>
            <select v-model="form.preferred_provider" class="select">
              <option value="">自动推荐（{{ formatProviderLabel(envStore.status?.selected_gpu?.recommended_provider || envStore.provider) }}）</option>
              <option value="cuda">CUDA（NVIDIA）</option>
              <option value="xpu">Intel XPU（Arc / Core Ultra）</option>
              <option value="rocm">AMD ROCm（官方 Win11 支持型号）</option>
              <option value="directml">DirectML（通用兜底，建议 0.5B–3B）</option>
              <option value="cpu">CPU 模式</option>
            </select>
            <span v-if="envStore.status?.selected_gpu?.provider_note" class="field-hint">
              {{ envStore.status.selected_gpu.provider_note }}
            </span>
          </div>

          <div class="form-field">
            <label class="field-label">目标 GPU 设备（preferred_gpu_index）</label>
            <select v-model.number="form.preferred_gpu_index" class="select">
              <option :value="-1">自动选择首选 GPU</option>
              <option v-for="gpu in envStore.gpuCandidates" :key="gpu.index" :value="gpu.index">
                #{{ gpu.index }} {{ gpu.name }}（{{ gpu.vram_gb > 0 ? `${gpu.vram_gb.toFixed(1)} GB` : '显存未知' }}）
              </option>
            </select>
          </div>
        </div>

        <div class="form-field">
          <label class="field-label">PyTorch Wheel 索引源覆盖（pytorch_index_url，可选）</label>
          <input
            v-model="form.pytorch_index_url"
            type="text"
            class="input font-mono"
            placeholder="留空自动选择官方匹配源，例如 https://download.pytorch.org/whl/cu124"
          />
        </div>

        <label v-if="showExperimentalQLoRA" class="checkbox-label">
          <input v-model="form.experimental_qlora" type="checkbox" />
          <span>开启实验性 QLoRA（仅 XPU / ROCm 可选；不保证所有显卡与驱动兼容）</span>
        </label>
      </div>
    </section>

    <!-- 独立 Python 运行环境 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">独立 Python 运行环境</h3>
          <p class="section-sub">
            {{
              envStore.isTorch
                ? 'torch-venv 用于微调、融合与 Transformers 推理，导出 GGUF 可直接复用 torch-venv，kb-venv 仅用于知识库 CPU 解析与检索'
                : 'mlx-venv 用于微调与推理，gguf-venv 用于 GGUF 转换，kb-venv 用于知识库文档解析与 CPU 向量检索，三者互不干扰'
            }}
          </p>
        </div>
      </div>
      <div class="panel-body form-stack">
        <div class="venv-grid">
          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>{{ venvName }}（训练与服务）</strong>
                <div class="field-hint tabular-nums">
                  <template v-if="envStore.runtimeReady && envStore.isTorch">
                    Python {{ envStore.status?.python_version }} · PyTorch {{ envStore.status?.torch_version }} ·
                    {{ formatProviderLabel(envStore.status?.installed_provider || envStore.provider) }}
                  </template>
                  <template v-else-if="envStore.runtimeReady">
                    Python {{ envStore.status?.python_version }} · mlx {{ envStore.status?.mlx_version }} · mlx-lm
                    {{ envStore.status?.mlx_lm_version }}
                  </template>
                  <template v-else>
                    尚未就绪，请点击下方按钮安装
                    <template v-if="envStore.isTorch && envStore.capabilities?.install_size_hint_gb">
                      （约 {{ envStore.capabilities.install_size_hint_gb }}）
                    </template>
                  </template>
                </div>
              </div>
              <span
                class="badge"
                :class="
                  envStore.providerMismatch
                    ? 'badge-warn'
                    : envStore.runtimeReady
                      ? 'badge-ok'
                      : 'badge-warn'
                "
              >
                {{
                  envStore.providerMismatch
                    ? '后端不一致'
                    : envStore.runtimeReady
                      ? '已就绪'
                      : '待安装'
                }}
              </span>
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="envStore.installingRuntime || !envStore.archSupported"
                @click="handleInstallRuntime(false)"
              >
                <Loader2 v-if="envStore.installingRuntime" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>
                  {{
                    envStore.providerMismatch
                      ? `重建 ${venvName}`
                      : envStore.runtimeReady
                        ? '修复/重检环境'
                        : `安装 ${venvName}`
                  }}
                </span>
              </button>
              <button
                v-if="envStore.runtimeReady"
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="envStore.installingRuntime"
                @click="handleInstallRuntime(true)"
              >
                {{ envStore.isTorch ? '升级训练依赖' : '升级 mlx-lm' }}
              </button>
            </div>
          </div>

          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>{{ envStore.isTorch ? 'GGUF 转换与 llama-server' : 'gguf-venv（模型转换）' }}</strong>
                <div class="field-hint">
                  {{
                    envStore.isTorch
                      ? '复用 torch-venv 并自动下载 convert_hf_to_gguf.py；GGUF 对话需 llama-server'
                      : envStore.ggufReady
                        ? '转换依赖已安装完成'
                        : '仅在需要通用 llama.cpp 转换 GGUF 时使用'
                  }}
                </div>
              </div>
              <span
                class="badge"
                :class="
                  envStore.isTorch
                    ? envStore.status?.convert_script_path
                      ? 'badge-ok'
                      : 'badge-neutral'
                    : envStore.ggufReady
                      ? 'badge-ok'
                      : 'badge-neutral'
                "
              >
                {{
                  envStore.isTorch
                    ? envStore.status?.convert_script_path
                      ? '脚本已就绪'
                      : '待下载脚本'
                    : envStore.ggufReady
                      ? '已就绪'
                      : '未安装'
                }}
              </span>
            </div>
            <div class="path-text">
              llama-quantize：{{ envStore.status?.llama_quantize_path || '未检测到' }}
            </div>
            <div v-if="envStore.isTorch" class="path-text">
              llama-server：{{ envStore.llamaServerPath || '未检测到' }}
            </div>
            <div class="path-text">
              convert_hf_to_gguf.py：{{ envStore.status?.convert_script_path || '未检测到' }}
            </div>
            <div class="venv-actions">
              <button
                v-if="envStore.isTorch"
                type="button"
                class="btn btn-sm btn-primary"
                :disabled="envStore.downloadingGGUFScript"
                @click="handleDownloadGGUFScript"
              >
                <Loader2 v-if="envStore.downloadingGGUFScript" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>
                  {{ envStore.status?.convert_script_path ? '重新下载转换脚本' : '下载转换脚本' }}
                </span>
              </button>
              <button
                type="button"
                class="btn btn-sm btn-secondary"
                :disabled="envStore.installingGGUF"
                @click="handleInstallGGUF"
              >
                <Loader2 v-if="envStore.installingGGUF" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.isTorch ? '补装 GGUF 依赖' : envStore.ggufReady ? '修复 gguf-venv' : '安装 gguf-venv' }}</span>
              </button>
            </div>
          </div>

          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>知识库组件（kb-venv）</strong>
                <div class="field-hint">
                  轻量 CPU 依赖（不含 PyTorch），用于 PDF / DOCX 解析与向量推理
                </div>
              </div>
              <span class="badge" :class="envStore.kbReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.kbReady ? '已就绪' : '未安装' }}
              </span>
            </div>
            <div class="path-text">
              已安装组件：{{ envStore.status?.kb_packages || 'fastembed / pypdf / python-docx（未安装）' }}
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.kbReady ? 'btn-secondary' : 'btn-primary'"
                :disabled="envStore.installingKB || envStore.downloadingKBModel"
                @click="handleInstallKB"
              >
                <Loader2 v-if="envStore.installingKB" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.kbReady ? '修复/重检 kb-venv' : '安装 kb-venv' }}</span>
              </button>
            </div>
          </div>

          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>语义向量模型</strong>
                <div class="field-hint">
                  CPU ONNX 推理（约 95 MB），启用知识库混合检索（BM25 + 向量 + RRF）
                </div>
              </div>
              <span class="badge" :class="envStore.kbModelReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.kbModelReady ? '已下载' : '未下载' }}
              </span>
            </div>
            <div class="path-text">
              模型名称：{{ envStore.status?.kb_model_name || 'BAAI/bge-small-zh-v1.5' }}
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.kbReady && !envStore.kbModelReady ? 'btn-primary' : 'btn-secondary'"
                :disabled="!envStore.kbReady || envStore.installingKB || envStore.downloadingKBModel"
                :title="!envStore.kbReady ? '请先安装 kb-venv 组件后再下载模型' : undefined"
                @click="handleDownloadKBModel"
              >
                <Loader2 v-if="envStore.downloadingKBModel" :size="12" class="spin" />
                <Sparkles v-else :size="12" />
                <span>{{ envStore.kbModelReady ? '重新校验模型' : '下载语义向量模型' }}</span>
              </button>
            </div>
          </div>

          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>语音识别环境（asr-venv）</strong>
                <div class="field-hint">
                  独立安装 faster-whisper，用于本地音频转文字与字幕导出
                </div>
              </div>
              <span class="badge" :class="envStore.asrReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.asrReady ? '已就绪' : '未安装' }}
              </span>
            </div>
            <div class="path-text">
              已安装组件：{{ envStore.status?.asr_packages || 'faster-whisper（未安装）' }}
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.asrReady ? 'btn-secondary' : 'btn-primary'"
                :disabled="envStore.installingASR"
                @click="handleInstallASR"
              >
                <Loader2 v-if="envStore.installingASR" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.asrReady ? '修复/重检 asr-venv' : '安装 asr-venv' }}</span>
              </button>
            </div>
          </div>

          <div v-if="!envStore.isTorch" class="venv-card">
            <div class="venv-head">
              <div>
                <strong>识图模型环境（vlm-venv）</strong>
                <div class="field-hint">
                  macOS Apple Silicon 独立安装 mlx-vlm，不污染 mlx-venv
                </div>
              </div>
              <span class="badge" :class="envStore.vlmReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.vlmReady ? '已就绪' : '未安装' }}
              </span>
            </div>
            <div class="path-text">
              mlx-vlm 版本：{{ envStore.status?.vlm_version || '未安装' }}
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.vlmReady ? 'btn-secondary' : 'btn-primary'"
                :disabled="envStore.installingVLM"
                @click="handleInstallVLM"
              >
                <Loader2 v-if="envStore.installingVLM" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.vlmReady ? '修复/重检 vlm-venv' : '安装 vlm-venv' }}</span>
              </button>
            </div>
          </div>

          <div v-else class="venv-card">
            <div class="venv-head">
              <div>
                <strong>识图依赖补装（pillow）</strong>
                <div class="field-hint">
                  复用 torch-venv 并带 torch_constraints.txt，保护 GPU 版 torch
                </div>
              </div>
              <span class="badge" :class="envStore.torchPillowReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.torchPillowReady ? '已就绪' : '未安装' }}
              </span>
            </div>
            <div class="path-text">
              Windows 识图模型需 pillow 进行图像解码
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.torchPillowReady ? 'btn-secondary' : 'btn-primary'"
                :disabled="!envStore.runtimeReady || envStore.installingTorchPillow"
                @click="handleInstallTorchPillow"
              >
                <Loader2 v-if="envStore.installingTorchPillow" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.torchPillowReady ? '重新校验 pillow' : '补装 pillow' }}</span>
              </button>
            </div>
          </div>

          <div v-if="!envStore.isTorch" class="venv-card">
            <div class="venv-head">
              <div>
                <strong>Qwen MLX 语音环境（mlx-audio-venv）</strong>
                <div class="field-hint">
                  macOS 主力：运行 mlx-community 量化版 Qwen3-ASR / Qwen3-TTS（Metal 加速，含 av 音频解码）
                </div>
              </div>
              <span class="badge" :class="envStore.mlxAudioReady ? 'badge-ok' : 'badge-neutral'">
                {{ envStore.mlxAudioReady ? '已就绪' : '未安装' }}
              </span>
            </div>
            <div class="path-text">
              mlx-audio 版本：{{ envStore.mlxAudioVersion || '未安装' }}
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="envStore.mlxAudioReady ? 'btn-secondary' : 'btn-primary'"
                :disabled="envStore.installingMLXAudio"
                @click="handleInstallMLXAudio"
              >
                <Loader2 v-if="envStore.installingMLXAudio" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>{{ envStore.mlxAudioReady ? '修复/重检 mlx-audio-venv' : '安装 mlx-audio-venv' }}</span>
              </button>
            </div>
          </div>

          <div class="venv-card">
            <div class="venv-head">
              <div>
                <strong>Qwen 语音环境（qwen-audio-venv）</strong>
                <div class="field-hint">
                  {{
                    envStore.isTorch
                      ? '运行官方 Qwen/Qwen3-ASR 与 Qwen3-TTS（检测到 N 卡自动安装 CUDA 版 torch + torchaudio）'
                      : '可选：用于直接运行官方 HF 原版 Qwen/* 权重（MPS / CPU，独立隔离 transformers==4.57.6）'
                  }}
                </div>
              </div>
              <span
                class="badge"
                :class="
                  envStore.qwenAudioProviderMismatch
                    ? 'badge-warn'
                    : envStore.qwenAudioReady
                      ? 'badge-ok'
                      : 'badge-neutral'
                "
              >
                {{
                  envStore.qwenAudioProviderMismatch
                    ? '后端不匹配'
                    : envStore.qwenAudioReady
                      ? `已就绪${envStore.qwenAudioProvider ? ` · ${envStore.qwenAudioProvider.toUpperCase()}` : ''}`
                      : '未安装'
                }}
              </span>
            </div>
            <div class="path-text">
              组件：{{ envStore.qwenAudioPackages || 'qwen-asr / qwen-tts / av（未安装）' }}
              <template v-if="envStore.qwenAudioProvider">
                · 当前后端：{{ envStore.qwenAudioProvider.toUpperCase() }}
              </template>
            </div>
            <div class="venv-actions">
              <button
                type="button"
                class="btn btn-sm"
                :class="
                  envStore.qwenAudioProviderMismatch || !envStore.qwenAudioReady
                    ? 'btn-primary'
                    : 'btn-secondary'
                "
                :disabled="envStore.installingQwenAudio"
                @click="handleInstallQwenAudio"
              >
                <Loader2 v-if="envStore.installingQwenAudio" :size="12" class="spin" />
                <Download v-else :size="12" />
                <span>
                  {{
                    envStore.qwenAudioProviderMismatch
                      ? '切换重装 qwen-audio-venv'
                      : envStore.qwenAudioReady
                        ? '修复/重检 qwen-audio-venv'
                        : '安装 qwen-audio-venv'
                  }}
                </span>
              </button>
            </div>
          </div>
        </div>

        <LogPanel
          v-if="envStore.installingRuntime || envStore.installingGGUF || envStore.installingKB || envStore.downloadingKBModel || envStore.installingASR || envStore.installingVLM || envStore.installingMLXAudio || envStore.installingQwenAudio || envStore.installingTorchPillow || installLogs.length > 0"
          :logs="installLogs"
          title="环境安装与升级日志"
          max-height="210px"
          show-clear
          @clear="installLogs = []"
        />
      </div>
    </section>

    <!-- HF Token 安全设置（绝不回显明文） -->
    <section class="panel">
      <div class="panel-header">
        <div class="header-with-icon">
          <KeyRound :size="15" />
          <div>
            <h3 class="section-title">Hugging Face 访问令牌（Token）</h3>
            <p class="section-sub">仅用于访问受限或私有仓库；客户端绝不会读取回显明文 Token</p>
          </div>
        </div>
        <span class="badge" :class="appStore.tokenStatus.configured ? 'badge-ok' : 'badge-neutral'">
          {{
            appStore.tokenStatus.configured
              ? `已配置 · ${formatTokenSource(appStore.tokenStatus.source)}`
              : '未配置'
          }}
        </span>
      </div>
      <div class="panel-body">
        <div class="input-row">
          <input
            v-model="newToken"
            type="password"
            class="input font-mono"
            placeholder="输入新的 HF Token（保存后仅显示配置状态与存储来源）"
          />
          <button
            type="button"
            class="btn btn-primary"
            :disabled="savingToken || !newToken.trim()"
            @click="handleSaveToken"
          >
            {{ savingToken ? '保存中…' : '保存 Token' }}
          </button>
          <button
            v-if="appStore.tokenStatus.configured"
            type="button"
            class="btn btn-danger"
            @click="deleteTokenOpen = true"
          >
            <Trash2 :size="13" />
            <span>删除 Token</span>
          </button>
        </div>
      </div>
    </section>

    <!-- 镜像源、路径与存储设置 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">网络镜像、工具路径与存储目录</h3>
          <p class="section-sub">修改后请点击右侧「保存设置」使配置生效</p>
        </div>
        <button type="button" class="btn btn-primary" :disabled="saving" @click="handleSaveSettings">
          <Loader2 v-if="saving" :size="14" class="spin" />
          <Save v-else :size="14" />
          <span>{{ saving ? '保存中…' : '保存设置' }}</span>
        </button>
      </div>
      <div class="panel-body form-stack">
        <div class="form-grid-2">
          <div class="form-field">
            <label class="field-label">Hugging Face 镜像端点</label>
            <input v-model="form.hf_endpoint" type="text" class="input font-mono" placeholder="https://hf-mirror.com" />
            <div class="quick-links">
              <button type="button" class="link-btn" @click="form.hf_endpoint = 'https://hf-mirror.com'">设为国内镜像</button>
              <button type="button" class="link-btn" @click="form.hf_endpoint = 'https://huggingface.co'">设为官方源</button>
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">PyPI 依赖镜像</label>
            <select v-model="form.pypi_mirror" class="select">
              <option value="tsinghua">清华镜像源（推荐）</option>
              <option value="default">PyPI 官方源</option>
            </select>
            <span class="field-hint font-mono">
              {{
                form.pypi_mirror === 'default'
                  ? '使用官方默认索引地址'
                  : 'https://pypi.tuna.tsinghua.edu.cn/simple'
              }}
            </span>
          </div>
          <div class="form-field">
            <label class="field-label">Python 下载镜像（可选）</label>
            <input v-model="form.python_install_mirror" type="text" class="input font-mono" placeholder="留空使用 uv 默认源" />
          </div>
          <div class="form-field">
            <label class="field-label">默认本地 API 端口</label>
            <input v-model.number="form.default_port" type="number" min="1024" max="65535" class="input tabular-nums" />
          </div>
        </div>

        <div class="form-grid-2">
          <div class="form-field">
            <label class="field-label">自定义 llama.cpp 目录（可选）</label>
            <div class="input-row">
              <input v-model="form.custom_llama_cpp_dir" type="text" class="input font-mono" placeholder="留空自动从系统路径检测" />
              <button type="button" class="btn btn-secondary" @click="pickLlamaDir">浏览</button>
              <button
                v-if="form.custom_llama_cpp_dir"
                type="button"
                class="btn btn-ghost btn-icon"
                title="清空"
                @click="form.custom_llama_cpp_dir = ''"
              >
                <X :size="14" />
              </button>
            </div>
          </div>
          <div class="form-field">
            <label class="field-label">自定义 uv 可执行文件路径（可选）</label>
            <div class="input-row">
              <input v-model="form.custom_uv_path" type="text" class="input font-mono" placeholder="留空优先使用内置或系统 uv" />
              <button type="button" class="btn btn-secondary" @click="pickUvPath">浏览</button>
              <button
                v-if="form.custom_uv_path"
                type="button"
                class="btn btn-ghost btn-icon"
                title="清空"
                @click="form.custom_uv_path = ''"
              >
                <X :size="14" />
              </button>
            </div>
          </div>
        </div>

        <div class="storage-divider" />

        <div class="form-field">
          <label class="field-label">
            <span>产物根目录（ArtifactsRoot）</span>
            <span class="badge badge-warn">仅对新项生效</span>
          </label>
          <div class="input-row">
            <input v-model="form.artifacts_root" type="text" class="input font-mono" placeholder="留空使用默认应用数据目录" />
            <button type="button" class="btn btn-secondary" @click="pickArtifactsRoot">浏览</button>
          </div>
          <span class="field-hint">修改后不会搬移已有数据集、训练记录、Adapter 或 GGUF 文件，仅影响后续新生成的产物。</span>
        </div>

        <div class="form-field">
          <label class="field-label">
            <span>Hugging Face 缓存目录列表（HFCacheDirs）</span>
            <span class="badge badge-warn">仅对新项生效</span>
          </label>
          <div class="cache-dir-list">
            <div v-if="form.hf_cache_dirs.length === 0" class="field-hint">
              当前未添加自定义缓存目录，将自动扫描默认 HF 缓存路径。
            </div>
            <div v-for="(dir, idx) in form.hf_cache_dirs" :key="`${dir}-${idx}`" class="cache-dir-item">
              <span class="path-text">{{ dir }}</span>
              <button type="button" class="btn btn-sm btn-ghost danger-icon" @click="removeHFCacheDir(idx)">
                <Trash2 :size="12" />
              </button>
            </div>
          </div>
          <div>
            <button type="button" class="btn btn-sm btn-secondary" @click="addHFCacheDir">
              <FolderPlus v-if="form.hf_cache_dirs.length === 0" :size="13" />
              <Plus v-else :size="13" />
              <span>添加缓存目录</span>
            </button>
          </div>
        </div>
      </div>
    </section>

    <!-- 一键清理缓存 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">一键清理缓存与中断残留</h3>
          <p class="section-sub">
            安全清理废弃环境、HF 下载中断残缺目录与锁残留、uv 缓存及临时 TTS 音频（绝不触碰共享 blobs/、有效模型、数据库或训练产物）
          </p>
        </div>
        <div class="header-actions">
          <button
            type="button"
            class="btn btn-secondary"
            :disabled="envStore.scanningCache || envStore.cleaningCache"
            @click="handleScanCache"
          >
            <RefreshCw :size="14" :class="{ spin: envStore.scanningCache }" />
            <span>{{ envStore.scanningCache ? '扫描中…' : '重新扫描' }}</span>
          </button>
          <button
            type="button"
            class="btn btn-danger-solid"
            :disabled="envStore.cleaningCache || envStore.scanningCache || selectedCacheIDs.length === 0"
            @click="cleanCacheOpen = true"
          >
            <Loader2 v-if="envStore.cleaningCache" :size="14" class="spin" />
            <Trash2 v-else :size="14" />
            <span>
              {{ envStore.cleaningCache ? '清理中…' : `一键清理 (${formatBytes(selectedCacheBytes)})` }}
            </span>
          </button>
        </div>
      </div>
      <div class="panel-body cache-list">
        <div v-if="!hasCleanableCache && !envStore.scanningCache" class="cache-empty">
          当前没有发现可清理的废弃缓存或中断下载残留。
        </div>
        <label
          v-for="item in cacheItems"
          :key="item.id"
          class="cache-row"
          :class="{ 'is-empty': item.item_count === 0 && item.size_bytes === 0 }"
        >
          <input
            type="checkbox"
            :checked="selectedCacheIDs.includes(item.id)"
            :disabled="envStore.cleaningCache || (item.item_count === 0 && item.size_bytes === 0)"
            @change="toggleCacheID(item.id)"
          />
          <div class="cache-row-info">
            <div class="cache-row-title">
              <span>{{ item.label }}</span>
              <span v-if="item.item_count > 0" class="badge badge-neutral tabular-nums">{{ item.item_count }} 项</span>
            </div>
            <div class="cache-row-desc">{{ item.description }}</div>
          </div>
          <div class="cache-row-size tabular-nums">{{ formatBytes(item.size_bytes) }}</div>
        </label>
      </div>
    </section>

    <!-- 诊断包导出 -->
    <section class="panel">
      <div class="panel-header">
        <div>
          <h3 class="section-title">故障排查与脱敏诊断包</h3>
          <p class="section-sub">自动脱敏移除 HF Token、API Key 及敏感参数，仅包含环境版本、数据库摘要与运行日志</p>
        </div>
        <button
          type="button"
          class="btn btn-secondary"
          :disabled="envStore.exportingDiagnostics"
          @click="handleExportDiagnostics"
        >
          <Loader2 v-if="envStore.exportingDiagnostics" :size="14" class="spin" />
          <FileArchive v-else :size="14" />
          <span>{{ envStore.exportingDiagnostics ? '正在打包…' : '导出脱敏诊断包 (.zip)' }}</span>
        </button>
      </div>
    </section>

    <!-- 清理缓存确认弹窗 -->
    <div v-if="cleanCacheOpen" class="modal-backdrop" @click.self="cleanCacheOpen = false">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">确认清理所选缓存</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="cleanCacheOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">
            将清理已勾选的 {{ selectedCacheIDs.length }} 类缓存（预计释放约 <strong>{{ formatBytes(selectedCacheBytes) }}</strong>）。有效模型权重、共享 blobs/、数据库与训练集均不受影响。
          </p>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="cleanCacheOpen = false">取消</button>
          <button type="button" class="btn btn-danger-solid" @click="confirmCleanCache">确认清理</button>
        </div>
      </div>
    </div>

    <!-- 删除 Token 确认弹窗 -->
    <div v-if="deleteTokenOpen" class="modal-backdrop" @click.self="deleteTokenOpen = false">
      <div class="modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3 class="modal-title">删除 HF Token 确认</h3>
          <button type="button" class="btn btn-ghost btn-icon" @click="deleteTokenOpen = false">
            <X :size="15" />
          </button>
        </div>
        <div class="modal-body">
          <p class="confirm-text">确定从本机安全存储中删除已保存的 Hugging Face Token 吗？</p>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-secondary" @click="deleteTokenOpen = false">取消</button>
          <button type="button" class="btn btn-danger-solid" @click="confirmDeleteToken">确认删除</button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.header-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.cache-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cache-empty {
  font-size: 13px;
  color: var(--text-secondary);
  padding: 4px 0;
}

.cache-row {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 10px 12px;
  border-radius: var(--radius-control);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
  cursor: pointer;
}

.cache-row.is-empty {
  opacity: 0.55;
  cursor: default;
}

.cache-row input[type='checkbox'] {
  margin-top: 3px;
}

.cache-row-info {
  flex: 1;
  min-width: 0;
}

.cache-row-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.cache-row-desc {
  margin-top: 2px;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.45;
}

.cache-row-size {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.kpi-sm {
  font-size: 13.5px;
}

.venv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.venv-card {
  padding: 13px 14px;
  border-radius: var(--radius-panel);
  border: 1px solid var(--border-default);
  background: var(--bg-surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.venv-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.venv-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: auto;
  padding-top: 4px;
}

.header-with-icon {
  display: flex;
  align-items: center;
  gap: 8px;
}

.quick-links {
  display: flex;
  align-items: center;
  gap: 10px;
}

.link-btn {
  padding: 0;
  border: 0;
  background: transparent;
  color: var(--accent-text);
  font-size: 11.5px;
  cursor: pointer;
}

.link-btn:hover {
  text-decoration: underline;
}

.storage-divider {
  height: 1px;
  background: var(--border-default);
}

.cache-dir-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.cache-dir-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  border-radius: var(--radius-control);
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
}

.danger-icon:hover:not(:disabled) {
  color: var(--status-err);
  background: var(--status-err-bg);
}

.confirm-text {
  margin: 0;
  font-size: 13px;
}

@media (max-width: 900px) {
  .venv-grid {
    grid-template-columns: 1fr;
  }
}
</style>
