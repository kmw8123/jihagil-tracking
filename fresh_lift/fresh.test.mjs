import test from 'node:test'
import assert from 'node:assert/strict'
import { LiftDetector } from '../lift_link/detector.mjs'
import { FreshDetector } from './fresh.mjs'

function feed(d, sign, update) {
  const p = t => 1000 * Math.exp(-sign * 2 * t / 8434.5)
  const t = Array.from({length:11}, (_, i) => i / 5)
  const result = d.update(2000, {acc:t.map(x => [x,9.8,0,0]), pressure:t.map(x => [x,p(x)])})
  assert.equal(result.direction, 0)
  const same = d.update(2500, {acc:[[2.4,9.8,0,0]], pressure:update})
  const next = d.update(3000, {acc:[[3,9.8,0,0]], pressure:[[3,p(2)]]})
  return [same.direction, next.direction]
}

test('same pressure observation is not a second vote in either direction', () => {
  for (const sign of [-1, 1]) {
    const model = {predict: () => ({label: sign > 0 ? 'ElevatorUp' : 'ElevatorDown'})}
    assert.deepEqual(feed(new LiftDetector(model), sign, []), [sign, sign])
    assert.deepEqual(feed(new FreshDetector(model), sign, []), [0, sign])
    assert.deepEqual(feed(new FreshDetector(model), sign, [[2.5,0]]), [0, sign])
  }
})

test('a late measurement cannot be assigned a fresh clock', () => {
  const detector = new FreshDetector({predict: () => ({label:'Other'})})
  detector.update(500, {pressure:[[.1,1000]]})
  assert.throws(() => detector.update(1000, {pressure:[[.1,1001]]}))
})
