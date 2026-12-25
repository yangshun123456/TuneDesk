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

export function formatDatasetFormat(fmt: string): string {
  switch (fmt) {
    case 'messages':
      return '对话格式 (messages)'
    case 'text':
      return '纯文本 (text)'
    case 'prompt_completion':
      return '问答对 (prompt_completion)'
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
