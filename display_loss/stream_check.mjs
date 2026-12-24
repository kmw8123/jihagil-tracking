// Local, single-process data pipe for parity.py. No files or network.
import { createInterface } from 'node:readline'
import { endianness } from 'node:os'
import { Display } from './stream.mjs'

if (endianness() !== 'LE') throw new Error('Little-endian runtime required for this check')

function unpack(input, ArrayType, n) {
  const b = Buffer.from(input, 'base64')
  if (b.byteLength !== n * ArrayType.BYTES_PER_ELEMENT) throw new Error('Wrong frame length')
  if (b.byteOffset % ArrayType.BYTES_PER_ELEMENT)
    return new ArrayType(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
  return new ArrayType(b.buffer, b.byteOffset, n)
}

function simulate(doc, weights) {
  const methods = [
    new Display(weights),
    new Display(weights, { strength: 1 }),
    new Display(weights, { strength: 1, memory: false }),
  ]
  const resets = Buffer.from(doc.reset, 'base64')
  const counts = Buffer.from(doc.counts, 'base64')
  const n = resets.length
  if (n !== counts.length) throw new Error('Wrong reset clock')
  const m = counts.reduce((total, x) => total + x, 0)
  const f = unpack(doc.x, Float32Array, m * 37)
  const delta = unpack(doc.vec, Float64Array, m * 2)
  const previous = unpack(doc.base, Float64Array, n * 3)
  const result = new Float64Array(12 * n + m)
  let j = 0
  for (let i = 0; i < n; i++) {
    const k = 12 * i
    const base = Number.isNaN(previous[3 * i]) ? null : previous.subarray(3 * i, 3 * i + 3)
    const frame = { base, reset: Boolean(resets[i]), x: [], vec: [] }
    const first = j
    for (let l = 0; l < counts[i]; l++, j++) {
      frame.x.push(f.subarray(37 * j, 37 * (j + 1)))
      frame.vec.push(delta.subarray(2 * j, 2 * (j + 1)))
    }
    for (let r = 0; r < methods.length; r++) {
      const { point, shift, prob, keep } = methods[r].push(frame)
      if (r === 0) {
        result.set(shift, k)
        result[k + 2] = keep
        result.set(prob, 12 * n + first)
      }
      result.set(point ?? [NaN, NaN, NaN], k + 3 + 3 * r)
    }
  }
  return Buffer.from(result.buffer).toString('base64')
}

let weights
const input = createInterface({ input: process.stdin, crlfDelay: Infinity })
for await (const line of input) {
  if (!weights) {
    weights = JSON.parse(line)
    new Display(weights)
    process.stdout.write('ready\n')
    continue
  }
  const answer = simulate(JSON.parse(line), weights)
  process.stdout.write(answer + '\n')
}
