export const TARGET_SAMPLE_RATE = 16000
export const CHUNK_SAMPLES = 4096

/**
 * 将单声道 Float32 PCM 线性重采样至 16kHz。
 */
export function resampleTo16k(input: Float32Array, inputRate: number): Float32Array {
  if (input.length === 0) return new Float32Array(0)
  if (inputRate <= 0 || inputRate === TARGET_SAMPLE_RATE) {
    return new Float32Array(input)
  }
  const ratio = inputRate / TARGET_SAMPLE_RATE
  const outLength = Math.max(1, Math.round(input.length / ratio))
  const out = new Float32Array(outLength)
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio
    const left = Math.floor(srcPos)
    const right = Math.min(input.length - 1, left + 1)
    const frac = srcPos - left
    out[i] = input[left] * (1 - frac) + input[right] * frac
  }
  return out
}

/**
 * 创建带相位状态的 16kHz 线性流式重采样器，避免 Worklet 128 样本分片跨块漂移与跳变。
 */
export function createStreamingResampler16k(inputRate: number): {
  push: (input: Float32Array) => Float32Array
  flush: () => Float32Array
} {
  const ratio = inputRate > 0 ? inputRate / TARGET_SAMPLE_RATE : 1
  let buf: Float32Array = new Float32Array(0)
  let srcPos = 0

  function push(input: Float32Array): Float32Array {
    if (input.length === 0) return new Float32Array(0)
    if (inputRate <= 0 || inputRate === TARGET_SAMPLE_RATE) {
      return new Float32Array(input)
    }
    const merged = new Float32Array(buf.length + input.length)
    merged.set(buf, 0)
    merged.set(input, buf.length)
    buf = merged

    const out: number[] = []
    while (Math.floor(srcPos) + 1 < buf.length) {
      const left = Math.floor(srcPos)
      const frac = srcPos - left
      out.push(buf[left] * (1 - frac) + buf[left + 1] * frac)
      srcPos += ratio
    }
    const drop = Math.min(Math.floor(srcPos), Math.max(0, buf.length - 1))
    if (drop > 0) {
      buf = buf.slice(drop)
      srcPos -= drop
    }
    return Float32Array.from(out)
  }

  function flush(): Float32Array {
    if (buf.length === 0 || inputRate <= 0 || inputRate === TARGET_SAMPLE_RATE) {
      buf = new Float32Array(0)
      srcPos = 0
      return new Float32Array(0)
    }
    const out: number[] = []
    while (srcPos < buf.length) {
      const left = Math.floor(srcPos)
      const right = Math.min(buf.length - 1, left + 1)
      const frac = srcPos - left
      out.push(buf[left] * (1 - frac) + buf[right] * frac)
      srcPos += ratio
    }
    buf = new Float32Array(0)
    srcPos = 0
    return Float32Array.from(out)
  }

  return { push, flush }
}

/**
 * 将 [-1, 1] Float32 样本限幅并编码为小端 Int16 PCM 字节数组。
 */
export function float32ToPCM16Bytes(samples: Float32Array): Uint8Array {
  const bytes = new Uint8Array(samples.length * 2)
  const view = new DataView(bytes.buffer)
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]))
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767)
    view.setInt16(i * 2, int16, true)
  }
  return bytes
}

/**
 * 计算归一化 RMS 音量电平（0..1）。
 */
export function calcRMS(samples: Float32Array): number {
  if (samples.length === 0) return 0
  let sumSq = 0
  for (let i = 0; i < samples.length; i++) {
    sumSq += samples[i] * samples[i]
  }
  return Math.min(1, Math.sqrt(sumSq / samples.length))
}

/**
 * 纯 JS 字节数组转 Base64（兼容浏览器与 Node，避免依赖 Buffer 或展开超长参数）。
 */
export function bytesToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000
  let binary = ''
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length))
    for (let j = 0; j < slice.length; j++) {
      binary += String.fromCharCode(slice[j])
    }
  }
  return btoa(binary)
}

/**
 * 按固定样本数拼接 Float32 分片，并在结束时 flush 剩余尾音。
 */
export function createPCMChunker(chunkSamples = CHUNK_SAMPLES): {
  push: (samples: Float32Array) => Float32Array[]
  flush: () => Float32Array | null
} {
  let pending: Float32Array = new Float32Array(0)

  function push(samples: Float32Array): Float32Array[] {
    if (samples.length === 0) return []
    const merged = new Float32Array(pending.length + samples.length)
    merged.set(pending, 0)
    merged.set(samples, pending.length)

    const out: Float32Array[] = []
    let offset = 0
    while (merged.length - offset >= chunkSamples) {
      out.push(merged.slice(offset, offset + chunkSamples))
      offset += chunkSamples
    }
    pending = merged.slice(offset)
    return out
  }

  function flush(): Float32Array | null {
    if (pending.length === 0) return null
    const tail = pending
    pending = new Float32Array(0)
    return tail
  }

  return { push, flush }
}
