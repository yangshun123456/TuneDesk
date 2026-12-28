export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let val = bytes
  let idx = 0
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024
    idx++
  }
  const fixed = idx === 0 ? 0 : val >= 100 ? 1 : 2
  return `${val.toFixed(fixed)} ${units[idx]}`
}

export function formatGB(bytes: number, digits = 1): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return `0.${'0'.repeat(digits)} GB`
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(digits)} GB`
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0 ms'
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(2)} 秒`
}

export function formatTime(ts: number | string | undefined): string {
  if (!ts) return '—'
  const num = typeof ts === 'number' ? (ts < 1e12 ? ts * 1000 : ts) : Date.parse(ts)
  if (!Number.isFinite(num)) return '—'
  const d = new Date(num)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

export function formatLogClock(ts: number): string {
  if (!ts) return ''
  const ms = ts < 1e12 ? ts * 1000 : ts
  const d = new Date(ms)
  if (!Number.isFinite(d.getTime())) return ''
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
}

export function formatPercent(ratio: number, digits = 1): string {
  if (!Number.isFinite(ratio)) return '0%'
  return `${(ratio * 100).toFixed(digits)}%`
}

export function formatLR(lr: number): string {
  if (!Number.isFinite(lr) || lr === 0) return '0'
  if (Math.abs(lr) < 0.001) return lr.toExponential(2)
  return lr.toFixed(6).replace(/0+$/, '').replace(/\.$/, '')
}

export function formatTaskKind(kind: string): string {
  switch (kind) {
    case 'train':
      return '模型微调训练'
    case 'fuse':
      return '融合 LoRA 权重'
    case 'export_gguf':
      return '导出 GGUF'
    case 'convert_mlx':
      return 'HF 转 MLX'
    case 'serve':
      return '本地 API 服务'
    case 'compare_eval':
      return '基座对比评测'
    case 'download':
      return '模型下载'
    case 'env_install':
      return '环境依赖安装'
    case 'dataset_op':
      return '数据集处理'
    default:
      return kind || '后台任务'
  }
}

export function routeForTaskKind(kind: string): 'models' | 'train' | 'adapters' | 'export' | 'chat' | 'settings' {
  switch (kind) {
    case 'train':
      return 'train'
    case 'fuse':
    case 'compare_eval':
      return 'adapters'
    case 'export_gguf':
      return 'export'
    case 'convert_mlx':
    case 'download':
      return 'models'
    case 'serve':
      return 'chat'
    default:
      return 'settings'
  }
}

export function formatModelSource(source: string): string {
  switch (source) {
    case 'hf_cache':
      return 'HF 缓存'
    case 'manual':
      return '手动导入'
    case 'converted':
      return 'HF 转换'
    case 'fused':
      return '已融合'
    default:
      return source || '未知来源'
  }
}

export function formatQuantLabel(bits: number): string {
  if (bits > 0) return `${bits}-bit`
  return 'F16/BF16'
}

export function formatParamsCount(total: number): string {
  if (!Number.isFinite(total) || total <= 0) return ''
  if (total >= 1e12) return `${(total / 1e12).toFixed(total >= 1e13 ? 0 : 1)}T`
  if (total >= 1e9) return `${(total / 1e9).toFixed(total >= 1e10 ? 0 : 1)}B`
  if (total >= 1e6) return `${Math.round(total / 1e6)}M`
  return `${Math.round(total)}`
}

export interface ModelCategoryInfo {
  label: string
  cls: string
}

export function formatModelCategory(pipelineTag: string, tags: string[] = []): ModelCategoryInfo {
  const tag = (pipelineTag || '').toLowerCase()
  const lowerTags = tags.map((t) => t.toLowerCase())
  const exactMap: Record<string, ModelCategoryInfo> = {
    'text-generation': { label: '语言模型', cls: 'badge-ok' },
    'text2text-generation': { label: '文本生成', cls: 'badge-ok' },
    conversational: { label: '对话模型', cls: 'badge-ok' },
    'fill-mask': { label: '掩码填充', cls: 'badge-neutral' },
    summarization: { label: '文本摘要', cls: 'badge-ok' },
    translation: { label: '机器翻译', cls: 'badge-ok' },
    'question-answering': { label: '抽取问答', cls: 'badge-neutral' },
    'table-question-answering': { label: '表格问答', cls: 'badge-neutral' },
    'text-classification': { label: '文本分类', cls: 'badge-neutral' },
    'token-classification': { label: '序列标注', cls: 'badge-neutral' },
    'zero-shot-classification': { label: '零样本分类', cls: 'badge-neutral' },
    'feature-extraction': { label: '向量嵌入', cls: 'badge-neutral' },
    'sentence-similarity': { label: '句向量', cls: 'badge-neutral' },
    'image-text-to-text': { label: '多模态/识图', cls: 'badge-accent' },
    'visual-question-answering': { label: '视觉问答', cls: 'badge-accent' },
    'document-question-answering': { label: '文档问答', cls: 'badge-accent' },
    'video-text-to-text': { label: '视频理解', cls: 'badge-accent' },
    'any-to-any': { label: '全模态', cls: 'badge-accent' },
    'text-to-image': { label: '文生图', cls: 'badge-warn' },
    'image-to-image': { label: '图生图', cls: 'badge-warn' },
    'image-to-text': { label: '图生文', cls: 'badge-warn' },
    'object-detection': { label: '目标检测', cls: 'badge-warn' },
    'image-segmentation': { label: '图像分割', cls: 'badge-warn' },
    'image-classification': { label: '图像分类', cls: 'badge-warn' },
    'depth-estimation': { label: '深度估计', cls: 'badge-warn' },
    'zero-shot-image-classification': { label: '零样本识图', cls: 'badge-warn' },
    'image-feature-extraction': { label: '图像特征', cls: 'badge-warn' },
    'keypoint-detection': { label: '关键点检测', cls: 'badge-warn' },
    'automatic-speech-recognition': { label: '语音识别 ASR', cls: 'badge-accent' },
    'text-to-speech': { label: '语音合成 TTS', cls: 'badge-accent' },
    'text-to-audio': { label: '音频/音乐', cls: 'badge-neutral' },
    'audio-classification': { label: '音频分类', cls: 'badge-neutral' },
    'audio-to-audio': { label: '音频转换', cls: 'badge-neutral' },
    'text-to-video': { label: '文生视频', cls: 'badge-warn' },
    'image-to-video': { label: '图生视频', cls: 'badge-warn' },
    'video-classification': { label: '视频分类', cls: 'badge-warn' },
    'text-to-3d': { label: '文生 3D', cls: 'badge-warn' },
    'image-to-3d': { label: '图生 3D', cls: 'badge-warn' },
    'tabular-classification': { label: '表格分类', cls: 'badge-neutral' },
    'tabular-regression': { label: '表格回归', cls: 'badge-neutral' },
    'reinforcement-learning': { label: '强化学习', cls: 'badge-neutral' },
    'graph-ml': { label: '图机器学习', cls: 'badge-neutral' },
    robotics: { label: '机器人/VLA', cls: 'badge-accent' },
  }
  if (exactMap[tag]) return exactMap[tag]
  if (
    lowerTags.includes('image-text-to-text') ||
    lowerTags.includes('multimodal') ||
    lowerTags.includes('vision')
  ) {
    return { label: '多模态', cls: 'badge-accent' }
  }
  if (lowerTags.includes('text-generation')) {
    return { label: '语言模型', cls: 'badge-ok' }
  }
  return { label: pipelineTag || '通用', cls: 'badge-neutral' }
}

export interface HFModelCompatibility {
  usable: boolean
  capability: 'llm' | 'vlm' | 'asr' | 'tts' | 'other'
  label: string
  detail: string
}

const UNSUPPORTED_FORMAT_RE = /(?:^|[-_./])(gguf|onnx|tflite|coreml|openvino|tensorrt)(?:$|[-_./])/i
const UNSUPPORTED_FORMAT_TAGS = new Set(['gguf', 'onnx', 'tflite', 'coreml', 'openvino', 'tensorrt'])
const QWEN3_ASR_RE = /qwen3[-_]?asr/i
const QWEN3_TTS_RE = /qwen3[-_]?tts/i

/**
 * 判断 Hugging Face 模型在当前 TuneDesk 后端是否可直接下载入库并运行。
 */
export function assessHFModelCompatibility(
  repoId: string,
  pipelineTag: string | undefined,
  tags: string[] | undefined,
  isTorch: boolean,
): HFModelCompatibility {
  const repo = (repoId || '').trim().toLowerCase()
  const ptag = (pipelineTag || '').trim().toLowerCase()
  const lowerTags = (tags || []).map((t) => String(t).trim().toLowerCase()).filter(Boolean)
  const tagSet = new Set(lowerTags)

  const formatMatch = UNSUPPORTED_FORMAT_RE.exec(repo)
  if (formatMatch) {
    const fmt = formatMatch[1].toUpperCase()
    return {
      usable: false,
      capability: 'other',
      label: `${fmt} 暂不支持`,
      detail: `本地模型库与语音后端暂仅识别 safetensors 格式（config.json + *.safetensors），不支持 ${fmt}。`,
    }
  }
  const hasBadFormatTag = lowerTags.some((t) => UNSUPPORTED_FORMAT_TAGS.has(t))
  if (hasBadFormatTag && !tagSet.has('safetensors')) {
    return {
      usable: false,
      capability: 'other',
      label: '非 safetensors',
      detail: '仓库未提供 safetensors 权重，暂无法直接入库运行。',
    }
  }

  const isMLXOnly =
    repo.startsWith('mlx-community/') || (tagSet.has('mlx') && !tagSet.has('transformers'))
  if (isTorch && isMLXOnly) {
    return {
      usable: false,
      capability: 'other',
      label: '仅 macOS MLX',
      detail: 'MLX 专用量化格式仅支持 macOS Apple Silicon，Windows 请选择官方 safetensors 仓库。',
    }
  }

  if (ptag === 'text-generation') {
    return { usable: true, capability: 'llm', label: '可用', detail: '支持本地对话与微调' }
  }
  if (ptag === 'image-text-to-text') {
    return { usable: true, capability: 'vlm', label: '可用', detail: '支持本地识图对话' }
  }
  if (ptag === 'automatic-speech-recognition') {
    const isQwen3ASR = QWEN3_ASR_RE.test(repo) || lowerTags.some((t) => QWEN3_ASR_RE.test(t))
    if (isQwen3ASR) {
      return { usable: true, capability: 'asr', label: '可用', detail: '支持本地 Qwen3-ASR 语音转写（仅推理）' }
    }
    return {
      usable: false,
      capability: 'asr',
      label: '仅支持 Qwen3-ASR',
      detail: '本地 ASR 仓库仅支持 Qwen3-ASR（如需使用 Whisper，请直接在「语音工具」选用 faster-whisper 内置规格）。',
    }
  }
  if (ptag === 'text-to-speech') {
    const isQwen3TTS = QWEN3_TTS_RE.test(repo) || lowerTags.some((t) => QWEN3_TTS_RE.test(t))
    if (isQwen3TTS) {
      return { usable: true, capability: 'tts', label: '可用', detail: '支持本地 Qwen3-TTS 语音合成（仅推理）' }
    }
    return {
      usable: false,
      capability: 'tts',
      label: '仅支持 Qwen3-TTS',
      detail: '本地 TTS 仅支持 Qwen3-TTS 模型（推荐 CustomVoice 变体，免参考音频）。',
    }
  }

  return {
    usable: false,
    capability: 'other',
    label: '暂不支持此类任务',
    detail: 'TuneDesk 目前仅直接运行对话（text-generation）、识图（image-text-to-text）、Qwen3-ASR 与 Qwen3-TTS 模型。',
  }
}

export interface HFModelFitInfo {
  inferGB: number
  trainGB: number
  label: string
  cls: string
  detail: string
}

export function estimateHFModelFit(
  estSizeBytes: number,
  repoId: string,
  tags: string[] | undefined,
  totalMemGB: number,
  isTorch: boolean,
  pipelineTag = '',
): HFModelFitInfo {
  const compat = assessHFModelCompatibility(repoId, pipelineTag, tags, isTorch)
  const weightGB = Number.isFinite(estSizeBytes) && estSizeBytes > 0 ? estSizeBytes / (1024 * 1024 * 1024) : 0
  const inferGB = weightGB > 0 ? weightGB * 1.2 + 0.8 : 0
  const trainGB = weightGB > 0 ? weightGB * 1.15 + 3.2 : 0

  if (pipelineTag && !compat.usable) {
    return {
      inferGB,
      trainGB,
      label: compat.label,
      cls: 'badge-warn',
      detail: compat.detail,
    }
  }
  if (!Number.isFinite(estSizeBytes) || estSizeBytes <= 0) {
    return { inferGB: 0, trainGB: 0, label: '待估算', cls: 'badge-neutral', detail: '未获取到参数规模元信息' }
  }

  if (compat.capability === 'asr' || compat.capability === 'tts') {
    if (totalMemGB <= 0) {
      return {
        inferGB,
        trainGB: 0,
        label: '语音推理可用',
        cls: 'badge-ok',
        detail: `仅用于语音推理（约 ${inferGB.toFixed(1)} GB）`,
      }
    }
    if (inferGB <= totalMemGB * 0.75) {
      return {
        inferGB,
        trainGB: 0,
        label: '强烈推荐',
        cls: 'badge-ok',
        detail: `语音推理内存较宽裕（约占 ${Math.round((inferGB / totalMemGB) * 100)}%）`,
      }
    }
    return {
      inferGB,
      trainGB: 0,
      label: '内存偏紧',
      cls: 'badge-warn',
      detail: `语音推理约需 ${inferGB.toFixed(1)} GB，建议关闭后台占用程序`,
    }
  }

  const lowerRepo = (repoId || '').toLowerCase()
  const lowerTags = (tags || []).map((t) => t.toLowerCase())
  const isMLXOnly = lowerRepo.startsWith('mlx-community/') || (lowerTags.includes('mlx') && !lowerTags.includes('transformers'))
  if (isTorch && isMLXOnly) {
    return {
      inferGB,
      trainGB,
      label: '仅 macOS MLX',
      cls: 'badge-warn',
      detail: 'MLX 专用格式无法在 Windows PyTorch 后端直接训练',
    }
  }
  if (totalMemGB <= 0) {
    return {
      inferGB,
      trainGB,
      label: '参考估算',
      cls: 'badge-neutral',
      detail: `推理约 ${inferGB.toFixed(1)} GB / 微调约 ${trainGB.toFixed(1)} GB`,
    }
  }
  if (trainGB <= totalMemGB * 0.65) {
    return {
      inferGB,
      trainGB,
      label: '强烈推荐',
      cls: 'badge-ok',
      detail: `推理与微调均较宽裕（微调约占 ${Math.round((trainGB / totalMemGB) * 100)}%）`,
    }
  }
  if (trainGB <= totalMemGB * 0.85) {
    return {
      inferGB,
      trainGB,
      label: '推荐尝试',
      cls: 'badge-accent',
      detail: `可尝试 QLoRA/LoRA 微调，建议关闭后台高内存软件`,
    }
  }
  if (inferGB <= totalMemGB * 0.8) {
    return {
      inferGB,
      trainGB,
      label: '仅限推理',
      cls: 'badge-warn',
      detail: `预计够聊天推理，微调容易内存不足（OOM）`,
    }
  }
  return {
    inferGB,
    trainGB,
    label: '内存不足',
    cls: 'badge-err',
    detail: `预计超过本机 ${totalMemGB.toFixed(0)} GB 可用内存，不建议下载`,
  }
}

export function formatDatasetFormat(fmt: string): string {
  switch (fmt) {
    case 'messages':
      return '对话格式 (messages)'
    case 'text':
      return '纯文本 (text)'
    case 'prompt_completion':
      return '问答对 (prompt_completion)'
    case 'alpaca':
      return 'Alpaca 指令 (alpaca)'
    default:
      return fmt || '未知格式'
  }
}

export function formatRunStatus(status: string): string {
  switch (status) {
    case 'running':
      return '训练中'
    case 'completed':
      return '已完成'
    case 'stopped':
      return '已停止'
    case 'failed':
      return '失败'
    default:
      return status || '未知'
  }
}

export function runStatusTone(status: string): 'accent' | 'ok' | 'warn' | 'err' | 'neutral' {
  switch (status) {
    case 'running':
      return 'accent'
    case 'completed':
      return 'ok'
    case 'stopped':
      return 'warn'
    case 'failed':
      return 'err'
    default:
      return 'neutral'
  }
}

export function formatExportStatus(status: string): string {
  switch (status) {
    case 'running':
      return '导出中'
    case 'completed':
      return '已完成'
    case 'stopped':
      return '已取消'
    case 'failed':
      return '失败'
    default:
      return status || '未知'
  }
}

export function formatServerState(state: string): string {
  switch (state) {
    case 'running':
      return '运行中'
    case 'starting':
      return '启动中'
    case 'failed':
      return '启动失败'
    case 'stopped':
    default:
      return '已停止'
  }
}

export function formatMemoryTier(tier: string): string {
  switch (tier) {
    case '8gb':
      return '8 GB 档位'
    case '16gb':
      return '16 GB 档位'
    case '24gb':
      return '24 GB 档位'
    case '32gb+':
      return '32 GB+ 档位'
    default:
      return tier || '未知档位'
  }
}

export function formatUVSource(source: string): string {
  switch (source) {
    case 'bundled':
      return '应用内置'
    case 'custom':
      return '自定义路径'
    case 'system':
      return '系统环境'
    case 'missing':
    default:
      return '未检测到'
  }
}

export function formatTokenSource(source: string): string {
  switch (source) {
    case 'keychain':
      return 'macOS 钥匙串'
    case 'file':
      return '本地受限权限文件'
    default:
      return '未配置'
  }
}

export function formatExportRoute(route: string): string {
  return route === 'native_f16' ? '原生 F16' : '通用 llama.cpp 转换+量化'
}

export function formatTrainMode(mode: string): string {
  switch (mode) {
    case 'qlora':
      return 'QLoRA'
    case 'lora':
      return 'LoRA'
    case 'dora':
      return 'DoRA'
    default:
      return mode
  }
}

export function formatProviderLabel(provider: string): string {
  switch ((provider || '').toLowerCase()) {
    case 'mlx':
      return 'MLX'
    case 'cuda':
      return 'CUDA'
    case 'xpu':
      return 'Intel XPU'
    case 'rocm':
      return 'AMD ROCm'
    case 'directml':
      return 'DirectML'
    case 'cpu':
      return 'CPU'
    default:
      return provider || '自动检测'
  }
}

export function basenamePath(path: string): string {
  return (path || '').split(/[/\\]/).filter(Boolean).pop() || ''
}

export function formatCount(n: number): string {
  if (!Number.isFinite(n)) return '0'
  if (n >= 10000) return `${(n / 10000).toFixed(1)} 万`
  return n.toLocaleString('zh-CN')
}

export function formatDuration(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds < 0) return '—'
  const sec = Math.round(totalSeconds)
  if (sec < 60) return `${sec} 秒`
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  if (h > 0) {
    return m > 0 ? `${h} 小时 ${m} 分` : `${h} 小时`
  }
  return s > 0 && m < 10 ? `${m} 分 ${s} 秒` : `${m} 分`
}

export function formatClockETA(unixSec: number): string {
  if (!Number.isFinite(unixSec) || unixSec <= 0) return '—'
  const target = new Date(unixSec * 1000)
  const now = new Date()
  const hh = String(target.getHours()).padStart(2, '0')
  const mm = String(target.getMinutes()).padStart(2, '0')
  const sameDay =
    target.getFullYear() === now.getFullYear() &&
    target.getMonth() === now.getMonth() &&
    target.getDate() === now.getDate()
  if (sameDay) return `${hh}:${mm}`
  const diffDays = Math.floor(
    (new Date(target.getFullYear(), target.getMonth(), target.getDate()).getTime() -
      new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()) /
      86400000,
  )
  if (diffDays === 1) return `明天 ${hh}:${mm}`
  return `${String(target.getMonth() + 1).padStart(2, '0')}-${String(target.getDate()).padStart(2, '0')} ${hh}:${mm}`
}

export async function copyToClipboard(text: string): Promise<boolean> {
  if (!text) return false
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    try {
      const ta = document.createElement('textarea')
      ta.value = text
      ta.style.position = 'fixed'
      ta.style.opacity = '0'
      document.body.appendChild(ta)
      ta.focus()
      ta.select()
      const ok = document.execCommand('copy')
      document.body.removeChild(ta)
      return ok
    } catch {
      return false
    }
  }
}
