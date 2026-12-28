import test from 'node:test'
import assert from 'node:assert/strict'
import {
  CHUNK_SAMPLES,
  TARGET_SAMPLE_RATE,
  bytesToBase64,
  calcRMS,
  createPCMChunker,
  createStreamingResampler16k,
  float32ToPCM16Bytes,
  resampleTo16k,
} from './micAudioMath.ts'

test('constants match 16kHz 4096-sample spec', () => {
  assert.equal(TARGET_SAMPLE_RATE, 16000)
  assert.equal(CHUNK_SAMPLES, 4096)
})

test('resampleTo16k downsamples 48kHz and 44.1kHz smoothly', () => {
  const input48k = new Float32Array(4800)
  for (let i = 0; i < input48k.length; i++) input48k[i] = i / input48k.length
  const out48 = resampleTo16k(input48k, 48000)
  assert.equal(out48.length, 1600)
  assert.ok(Math.abs(out48[0] - 0) < 1e-4)
  assert.ok(out48[out48.length - 1] > 0.99 && out48[out48.length - 1] <= 1.0)

  const input44k = new Float32Array(4410)
  for (let i = 0; i < input44k.length; i++) input44k[i] = Math.sin((2 * Math.PI * 440 * i) / 44100)
  const out44 = resampleTo16k(input44k, 44100)
  assert.equal(out44.length, 1600)
  for (let i = 0; i < out44.length; i++) {
    assert.ok(out44[i] >= -1.0001 && out44[i] <= 1.0001)
  }

  const same = resampleTo16k(new Float32Array([0.2, -0.3]), 16000)
  assert.equal(same.length, 2)
  assert.ok(Math.abs(same[0] - 0.2) < 1e-6)
})

test('float32ToPCM16Bytes clips and encodes little-endian int16', () => {
  const bytes = float32ToPCM16Bytes(new Float32Array([-1.5, -1, 0, 1, 1.5]))
  assert.equal(bytes.length, 10)
  assert.equal(bytes.length % 2, 0)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  assert.equal(view.getInt16(0, true), -32768)
  assert.equal(view.getInt16(2, true), -32768)
  assert.equal(view.getInt16(4, true), 0)
  assert.equal(view.getInt16(6, true), 32767)
  assert.equal(view.getInt16(8, true), 32767)
})

test('createPCMChunker concatenates across pushes and flushes tail once', () => {
  const chunker = createPCMChunker(4096)
  const a = chunker.push(new Float32Array(2500).fill(0.25))
  assert.equal(a.length, 0)
  const b = chunker.push(new Float32Array(2500).fill(0.5))
  assert.equal(b.length, 1)
  assert.equal(b[0].length, 4096)
  assert.ok(Math.abs(b[0][0] - 0.25) < 1e-6)
  assert.ok(Math.abs(b[0][2500] - 0.5) < 1e-6)

  const tail = chunker.flush()
  assert.ok(tail !== null)
  assert.equal(tail.length, 904)
  assert.ok(Math.abs(tail[0] - 0.5) < 1e-6)
  assert.equal(chunker.flush(), null)
})

test('bytesToBase64 round-trips and calcRMS handles silence and square wave', () => {
  const raw = new Uint8Array([0, 1, 127, 128, 255])
  const b64 = bytesToBase64(raw)
  const decoded = new Uint8Array(Buffer.from(b64, 'base64'))
  assert.deepEqual(decoded, raw)

  assert.equal(calcRMS(new Float32Array(0)), 0)
  assert.equal(calcRMS(new Float32Array(128)), 0)
  assert.ok(Math.abs(calcRMS(new Float32Array([1, -1, 1, -1])) - 1) < 1e-6)
})

test('createStreamingResampler16k keeps exact length and continuity across 128-sample chunks', () => {
  for (const rate of [48000, 44100]) {
    const resampler = createStreamingResampler16k(rate)
    const parts: Float32Array[] = []
    for (let offset = 0; offset < rate; offset += 128) {
      const len = Math.min(128, rate - offset)
      const frame = new Float32Array(len)
      for (let i = 0; i < len; i++) {
        frame[i] = Math.sin((2 * Math.PI * 220 * (offset + i)) / rate)
      }
      parts.push(resampler.push(frame))
    }
    const tail = resampler.flush()
    if (tail.length > 0) parts.push(tail)

    const total = parts.reduce((acc, p) => acc + p.length, 0)
    assert.ok(
      Math.abs(total - 16000) <= 2,
      `rate=${rate}: expected ~16000 samples over 1s, got ${total}`,
    )

    const merged = new Float32Array(total)
    let pos = 0
    for (const p of parts) {
      merged.set(p, pos)
      pos += p.length
    }
    const maxStep = (2 * Math.PI * 220) / 16000 * 1.15
    for (let i = 1; i < merged.length; i++) {
      assert.ok(
        Math.abs(merged[i] - merged[i - 1]) <= maxStep,
        `rate=${rate}: discontinuity at sample ${i}: ${merged[i - 1]} -> ${merged[i]}`,
      )
    }
  }
})
