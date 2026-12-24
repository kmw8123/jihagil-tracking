// Causal inference for one prepared 0.5-second tick. No I/O or training data.
const WIDTH = 37, HIDDEN = 12
const RATE = .34, ADJUST = .45, LIMIT = 1.5

function vector(a, n) {
  if (!(Array.isArray(a) || ArrayBuffer.isView(a)) || a.length !== n)
    throw new TypeError('Unexpected vector shape')
  for (let i = 0; i < n; i++)
    if (!Number.isFinite(a[i])) throw new TypeError('Non-finite value')
  return a
}

function parameters(model) {
  const { w, b, head, intercept } = model
  if (!Array.isArray(w) || w.length !== WIDTH) throw new TypeError('Wrong network width')
  return {
    w: w.map(row => Float64Array.from(vector(row, HIDDEN))),
    b: Float64Array.from(vector(b, HIDDEN)),
    head: Float64Array.from(vector(head, HIDDEN)),
    intercept: vector(intercept, 1)[0],
  }
}

function mixture(net, x, vec) {
  if (!Array.isArray(x) || !Array.isArray(vec) || x.length !== vec.length || x.length > 10)
    throw new TypeError('Expected up to ten paired candidates')
  const prob = new Array(x.length)
  const hidden = new Float64Array(HIDDEN)
  let sum = 0
  for (let k = 0; k < x.length; k++) {
    const row = vector(x[k], WIDTH)
    const pair = vector(vec[k], 2)
    if (Math.hypot(pair[0], pair[1]) > 5 + 1e-6) throw new RangeError('Uncapped offset')
    hidden.fill(0)
    for (let j = 0; j < WIDTH; j++) {
      const v = Math.fround(row[j])
      if (Math.abs(v) > 3) throw new RangeError('Feature outside encoder range')
      const coeff = net.w[j]
      for (let q = 0; q < HIDDEN; q++) hidden[q] += v * coeff[q]
    }
    let score = 0
    for (let q = 0; q < HIDDEN; q++)
      score += Math.tanh(hidden[q] + net.b[q]) * net.head[q]
    prob[k] = Math.exp(score + net.intercept) / x.length
    sum += prob[k]
  }
  if (!Number.isFinite(sum)) throw new RangeError('Invalid mixture weights')
  // One explicit zero-offset option has a fixed unnormalized weight of 1.
  let east = 0, north = 0
  for (let k = 0; k < x.length; k++) {
    prob[k] /= 1 + sum
    east += prob[k] * vec[k][0]
    north += prob[k] * vec[k][1]
  }
  return { shift: [east, north], prob, keep: 1 / (1 + sum) }
}

function clip(x, y, radius) {
  const norm = Math.hypot(x, y)
  if (norm <= radius) return [x, y]
  const ratio = radius / norm
  return [x * ratio, y * ratio]
}

/** One instance per walk. A null base still consumes a tick. */
export class Display {
  #model
  #strength
  #memory
  #index = 0
  #last = -1
  #point = null
  #error = [0, 0]

  constructor(weights, { strength = weights.strength, memory = true } = {}) {
    if (!Number.isFinite(strength) || strength < 0 || strength > 1 || typeof memory !== 'boolean')
      throw new TypeError('Invalid display settings')
    this.#model = parameters(weights.model)
    this.#strength = strength
    this.#memory = memory
  }

  push({ base, reset, x, vec }) {
    if (typeof reset !== 'boolean') throw new TypeError('Expected a reset flag')
    if (base !== null) vector(base, 3)
    const mix = mixture(this.#model, x, vec)
    const i = this.#index++
    if (base === null) {
      this.#error = [0, 0]
      return { ...mix, point: null }
    }
    const [bx, by, floor] = base
    let px = bx, py = by
    if (this.#strength && this.#last >= 0) {
      if (!reset && i === this.#last + 1) {
        const ox = mix.shift[0] * this.#strength
        const oy = mix.shift[1] * this.#strength
        if (this.#memory) {
          const [ex, ey] = this.#error
          const [dx, dy] = clip(RATE * (ox - ex), RATE * (oy - ey), ADJUST)
          px = bx + ex + dx
          py = by + ey + dy
        } else {
          px += ox
          py += oy
        }
      }
      // Clearing the correction does not waive the inter-frame speed limit.
      const [lx, ly] = this.#point
      const radius = LIMIT * (i - this.#last)
      if (Math.hypot(px - lx, py - ly) > radius) {
        const [dx, dy] = clip(px - lx, py - ly, radius)
        px = lx + dx
        py = ly + dy
      }
    }
    this.#error = [px - bx, py - by]
    this.#point = [px, py]
    this.#last = i
    return { ...mix, point: [px, py, floor] }
  }
}
