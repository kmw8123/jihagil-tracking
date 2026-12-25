// No filesystem, runtime dependency or access to the destination or elapsed route time.
const WIDTH = 24, TREES = 96, DEPTH = 9, NODE_BYTES = 12
export const INTERVAL_MS = 250
const ensure = (valid, reason) => { if (!valid) throw new RangeError(reason) }

function crc32(bytes) {
  let value = -1
  for (const b of bytes) {
    value ^= b
    for (let bit = 0; bit < 8; bit++) value = (value >>> 1) ^ ((value & 1) ? 0xedb88320 : 0)
  }
  return (~value) >>> 0
}

// Accept the exact slice of a Node Buffer as well as a browser ArrayBuffer.
export function decode(input) {
  const b = input instanceof ArrayBuffer ? new Uint8Array(input) : input
  ensure(b instanceof Uint8Array && b.byteLength >= 20, 'Invalid pace file')
  const data = new DataView(b.buffer, b.byteOffset, b.byteLength)
  const end = b.byteLength - 4
  const u16 = i => data.getUint16(i, true)
  ensure(String.fromCharCode(...b.subarray(0, 8)) === 'JHPACE01' &&
    u16(8) === WIDTH && u16(10) === TREES && u16(12) === DEPTH && u16(14) === 0,
  'Unexpected pace model')
  ensure(end <= 16 + TREES * (2 + NODE_BYTES * 1023) &&
    data.getUint32(end, true) === crc32(b.subarray(0, end)), 'Invalid pace checksum')
  let at = 16, nodes = 0
  const forest = []
  for (let t = 0; t < TREES; t++) {
    ensure(at + 2 <= end, 'Truncated tree')
    const n = u16(at)
    at += 2
    ensure(n && n <= 1023 && n % 2 && at + n * NODE_BYTES <= end, 'Invalid tree size')
    const f = new Int16Array(n), r = new Uint16Array(n), value = new Float64Array(n)
    for (let i = 0; i < n; i++, at += NODE_BYTES) {
      f[i] = data.getInt16(at, true)
      r[i] = u16(at + 2)
      value[i] = data.getFloat64(at + 4, true)
      ensure(Number.isFinite(value[i]), 'Invalid tree value')
    }
    // Recursively check the complete preorder once. Never execute input as code.
    const visit = (i, depth) => {
      ensure(i < n && depth <= DEPTH, 'Invalid tree depth')
      if (f[i] === -1) {
        ensure(r[i] === 0, 'Invalid leaf')
        return i + 1
      }
      ensure(f[i] >= 0 && f[i] < WIDTH && visit(i + 1, depth + 1) === r[i], 'Invalid tree edge')
      return visit(r[i], depth + 1)
    }
    ensure(visit(0, 0) === n, 'Unreachable tree data')
    forest.push({f, r, value})
    nodes += n
  }
  ensure(at === end, 'Trailing pace data')
  function predict(x) {
    ensure((Array.isArray(x) || x instanceof Float64Array || x instanceof Float32Array) &&
      x.length === WIDTH, 'Expected 24 input features')
    // scikit-learn converts X to float32, but stores thresholds and leaf values as doubles.
    const v = new Float32Array(WIDTH)
    for (let i = 0; i < WIDTH; i++) {
      ensure(Number.isFinite(x[i]), 'Nonfinite input')
      v[i] = x[i]
      ensure(Number.isFinite(v[i]), 'Feature out of range')
    }
    let sum = 0
    for (const {f, r, value} of forest) {
      let i = 0
      while (f[i] !== -1) i = v[f[i]] <= value[i] ? i + 1 : r[i]
      sum += value[i]
    }
    return sum / TREES
  }
  return Object.freeze({predict, features: WIDTH, trees: TREES, nodes})
}

// One instance per walk. Process one observation every 250 ms, including gaps.
// raw is a regression diagnostic. Integrate speed, never raw, in metres per second.
export class Pace {
  #model
  #momentum
  constructor(model) {
    ensure(typeof model?.predict === 'function', 'Expected a decoded pace model')
    this.#model = model
    this.reset()
  }
  reset() { this.#momentum = 1.1 }
  step(x, ok) {
    ensure(typeof ok === 'boolean', 'Expected a validity bit')
    if (!ok && x == null) return {raw: null, speed: 0, status: 'missing'}
    const raw = this.#model.predict(x)
    ensure(Number.isFinite(raw), 'Nonfinite prediction')
    if (!ok) return {raw, speed: 0, status: 'missing'}
    // The stop decision uses the unrounded feature, not the float32 tree inputs.
    if (x[0] < .14) return {raw, speed: 0, status: 'stopped'}
    this.#momentum = .8 * this.#momentum + .2 * Math.min(1.85, Math.max(.45, raw))
    return {raw, speed: this.#momentum, status: 'moving'}
  }
}
