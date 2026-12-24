import test from 'node:test'
import assert from 'node:assert/strict'
import { Display } from './stream.mjs'

const zeros = n => Array(n).fill(0)
const weights = (strength = 1) => ({
  model: {w: Array.from({length: 37}, () => zeros(12)), b: zeros(12), head: zeros(12), intercept: [0]},
  strength,
})
const frame = (base = [0, 0, -1], reset = false, vec = [[1, 0]]) => ({
  base, reset, vec, x: vec.map(() => zeros(37)),
})
function close(actual, expected, tol = 1e-12) {
  assert.ok(Math.abs(actual - expected) <= tol, `${actual} vs ${expected}`)
}

test('the first visible tick uses the supplied base and keeps its floor', () => {
  const d = new Display(weights())
  assert.equal(d.push(frame(null, true, [])).point, null)
  const x = d.push(frame([4, 0, -3]))
  assert.deepEqual(x.point, [4, 0, -3])
  assert.deepEqual(x.shift, [.5, 0])
  assert.deepEqual(x.prob, [.5])
  assert.equal(x.keep, .5)
})

test('empty packets, blind ticks and the fixed zero choice differ', () => {
  const d = new Display(weights())
  d.push(frame())
  close(d.push(frame()).point[0], .17)
  const f = d.push(frame([0, 0, -1], false, []))
  assert.deepEqual(f.shift, [0, 0])
  assert.deepEqual(f.prob, [])
  assert.equal(f.keep, 1)
  close(f.point[0], .17 * .66)
  assert.equal(d.push(frame(null, true, [])).point, null)
  close(d.push(frame()).point[0], 0)
})

test('duplicating the entire candidate set does not change the mixture', () => {
  const d = new Display(weights())
  const p = [[2, 1], [-1, 3]]
  const a = d.push(frame(undefined, false, p))
  const b = d.push(frame(undefined, false, p.concat(p)))
  assert.deepEqual(a.shift, [.25, 1])
  assert.deepEqual(a.shift, b.shift)
  assert.deepEqual(a.prob, [.25, .25])
  assert.equal(b.keep, a.keep)
})

test('uses every affine layer, float32 inputs and the normalization by count', () => {
  const w = weights()
  w.model.w[36][11] = 2
  w.model.b[11] = -.3
  w.model.head[11] = -2
  w.model.intercept[0] = -.1
  const input = frame(undefined, false, [[.5, 0], [0, -.5]])
  input.x[0][36] = .12345678
  const a = Math.exp(-.1 - 2 * Math.tanh(2 * Math.fround(.12345678) - .3)) / 2
  const b = Math.exp(-.1 - 2 * Math.tanh(-.3)) / 2
  const out = new Display(w).push(input)
  close(out.shift[0], .5 * a / (1 + a + b))
  close(out.shift[1], -.5 * b / (1 + a + b))
  close(out.keep + out.prob.reduce((s, x) => s + x), 1)
})

test('adjustment cap applies to vector length, then recovery resets on a new floor', () => {
  const d = new Display(weights())
  d.push(frame())
  const out = d.push(frame(undefined, false, [[3, -4]]))
  close(out.point[0], .27)
  close(out.point[1], -.36)
  assert.deepEqual(d.push(frame([0, 0, -2], true)).point, [0, 0, -2])
})

test('physical speed cap persists over an explicit reset and a gap', () => {
  const d = new Display(weights())
  d.push(frame())
  const a = d.push(frame([6, 8, -2], true))
  close(a.point[0], .9)
  close(a.point[1], 1.2)
  assert.equal(a.point[2], -2)
  d.push(frame(null, true, []))
  d.push(frame(null, true, []))
  const b = d.push(frame([6, 8, -2]))
  close(b.point[0], 3.6)
  close(b.point[1], 4.8)
})

test('zero strength bypasses even a large jump, matching the reference ablation', () => {
  const d = new Display(weights(0))
  d.push(frame())
  assert.deepEqual(d.push(frame([6, 8, -1])).point, [6, 8, -1])
  assert.equal(d.push(frame(null, true, [])).point, null)
})

test('explicit strength and memory-free control remain independent', () => {
  const w = weights(.25)
  const weak = new Display(w)
  const full = new Display(w, {strength: 1})
  const direct = new Display(w, {strength: 1, memory: false})
  for (const d of [weak, full, direct]) d.push(frame())
  close(weak.push(frame()).point[0], .0425)
  close(full.push(frame()).point[0], .17)
  close(direct.push(frame()).point[0], .5)
  close(direct.push(frame(undefined, false, [[5, 0]])).point[0], 2.)
})

test('invalid input fails before the internal clock or state advances', () => {
  const tracker = new Display(weights())
  tracker.push(frame())
  for (const f of [frame([100, NaN, 0]), frame(undefined, 0),
    frame(undefined, false, [[6, 0]]), { ...frame(), x: [[]] },
    { ...frame(), x: [Array(37).fill(Infinity)] }, { ...frame(), vec: [] },
    frame(undefined, false, Array(11).fill([1, 0]))]) {
    assert.throws(() => tracker.push(f))
  }
  close(tracker.push(frame([10, 0, 0], true)).point[0], 1.5)
})

test('rejects malformed weights and settings', () => {
  assert.throws(() => new Display(weights(-1)))
  assert.throws(() => new Display(weights(), {memory: 0}))
  const w = weights()
  w.model.w[12][1] = NaN
  assert.throws(() => new Display(w))
})

test('instances retain neither references to mutable model arrays nor past outputs', () => {
  const w = weights()
  const d = new Display(w)
  const first = d.push(frame())
  first.shift[0] = -3
  first.point[0] = -20
  w.model.intercept[0] = 100
  close(d.push(frame()).point[0], .17)
})
