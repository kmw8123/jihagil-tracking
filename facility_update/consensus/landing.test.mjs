import assert from 'node:assert/strict'
import test from 'node:test'
import {fileURLToPath} from 'node:url'
import {surface, distance} from '../surface.mjs'
import {pcProbe} from '../pc_surface.mjs'
import {strictMobile, strictPC} from '../strict_probe.mjs'
import {validateExit} from './landing.mjs'

const source = {point: [20, 0, -2], floor: 'G', paid: false}
const door = {point: [0, -4, 0], floor: 'B1', paid: false}
const lift = {from: source, to: door, kind: 'elevator', eligible: true, directionKnown: true}

// Like interchangeConfig, an empty path returns the supplied start, even
// where the engine cannot take one valid walking step.
function local(walk, fare = () => false) {
  return surface({probe(start) {
    let p = start.point
    return {point: p, paid: () => fare(p), walk(a, b, floor) {
      p = walk(a, b, floor)
      return p
    }}
  }})
}
const open = local((a, b) => b)
test('A lift starts at its registered destination. Its shaft offset is not part of the tail', () => {
  for (const tail of [[], [[0, 0]], [[0, 0], [0, 0]]]) {
    const result = validateExit(open, lift, tail)
    assert.deepEqual(result, door)
    assert.notEqual(result.point, door.point)
  }
  const result = validateExit(open, lift, [[.6, 0], [0, -.7]])
  assert.ok(distance(result.point, [.6, -4, -.7]) < 1e-7)
  assert.equal(result.floor, 'B1')
  assert.equal(result.paid, false)
})

test('Empty or stationary tails require a supported return to the door', () => {
  for (const unavailable of [local(() => null), local(a => a), local((a, b) => b[0] === 0 ? null : b)]) {
    assert.deepEqual(unavailable(door, []).point, door.point)
    assert.equal(validateExit(unavailable, lift, []), null)
    assert.equal(validateExit(unavailable, lift, [[0, 0]]), null)
  }
})

test('Intermediate walls, fare excursions and height changes cannot be bypassed by returning', () => {
  const excursion = [[.8, 0], [-.8, 0]]
  const between = p => p[0] >= .25 && p[0] <= .65
  for (const probe of [
    local((a, b) => between(b) ? null : b),
    local((a, b) => b, between),
    local((a, b) => [b[0], -4 + .8 * b[0], b[2]])
  ]) assert.equal(validateExit(probe, lift, excursion), null)
  assert.deepEqual(validateExit(open, lift, excursion), door)
})

test('Reject malformed or unsupported links and impossible half-second displacements', () => {
  for (const patch of [
    {eligible: false}, {directionKnown: false}, {direction: 'up'}, {simulationOnly: true},
    {kind: 'gate'}, {provenance: 'inferred'}, {fromSupport: {grounded: false}},
    {toSupport: {grounded: true, roundTrip: false}}, {to: {...door, paid: true}},
    {to: {...door, floor: 'G'}}, {to: {...door, floor: '1F'}}, {to: {...door, floor: 'TBD'}},
    {kind: 'escalator', modelOperation: 'up'}, {to: {...door, point: [NaN, -4, 0]}}
  ]) assert.equal(validateExit(open, {...lift, ...patch}, []), null)
  for (const tail of [undefined, null, [null], [[1, 1, 1]], [[Infinity, 0]], [[NaN, 0]],
      [[1.50001, 0]], [[1.1, 1.1]], [[0, 0], undefined]]) {
    assert.equal(validateExit(open, lift, tail), null)
  }
  assert.ok(validateExit(open, lift, [[1.5, 0]]))
})

test('Do not accept a response when support, zone, floor, hits or waypoint data conflict', () => {
  for (const patch of [
    {points: []}, {floor: 'B2'}, {paid: true}, {hits: [{}]},
    {crossings: 2}, {point: [100, -4, 0]}, {point: [0, Infinity, 0]}
  ]) assert.equal(validateExit((s, p) => ({...open(s, p), ...patch}), lift, []), null)
})

test('Local app cross-check. Only aggregates are printed', {
  skip: !process.env.FACILITY_LANDING_REAL
}, async t => {
  const {stations} = await import('../stations.mjs')
  const {extended} = await import('../maps/pc.mjs')
  const root = fileURLToPath(new URL('../../../station-guide/', import.meta.url))
  let n = 0
  function same(a, b) {
    assert.equal(!!a, !!b)
    if (!a) return
    assert.equal(a.floor, b.floor)
    assert.equal(a.paid, b.paid)
    assert.ok(a.point.every((v, i) => v === b.point[i]), 'Different probe positions')
  }
  function inspect(map, original, strict) {
    n++
    const stats = {station: map.station, eligible: 0, legacyZero: 0, supported: 0,
      held: 0, invalid: 0, weakZero: 0, displacedLift: 0, shortWalk: 0, blocked: 0}
    for (const l of map.links) {
      if (l.kind === 'gate') continue
      if (!l.eligible) {
        stats.held++
        assert.equal(validateExit(strict, l, []), null)
        continue
      }
      stats.eligible++
      const old = original(l.to, Array(4).fill(l.to.point))
      if (old && old.paid === l.to.paid && old.crossings === 0) stats.legacyZero++
      const standing = validateExit(strict, l, [])
      same(standing, validateExit(original, l, []))
      same(standing, validateExit(strict, l, Array(4).fill([0, 0])))
      const off = {...l, to: {...l.to, point: [10000, l.to.point[1], 10000]}}
      if (original(off.to, [off.to.point])) stats.weakZero++
      assert.equal(validateExit(strict, off, []), null)
      stats.invalid++
      if (!standing) continue
      stats.supported++
      assert.equal(standing.floor, l.to.floor)
      assert.equal(standing.paid, l.to.paid)
      assert.ok(distance(standing.point, l.to.point) <= .025)
      if (l.kind === 'elevator' && distance(l.from.point, l.to.point) > 1.35) stats.displacedLift++
      for (const v of [[.6, 0], [-.6, 0], [0, .6], [0, -.6]]) {
        const q = validateExit(strict, l, [v])
        same(q, validateExit(original, l, [v]))
        if (q) stats.shortWalk++
        else stats.blocked++
      }
    }
    t.diagnostic(JSON.stringify(stats))
    assert.ok(stats.supported > 0 && stats.shortWalk > 0)
    assert.equal(stats.shortWalk + stats.blocked, 4 * stats.supported)
  }
  await stations((map, original, cfg) => inspect(map, original, strictMobile(cfg, map)))
  for await (const row of extended(root, 'st-0150', (app, data, map) =>
    inspect(map, pcProbe(app, data), strictPC(app, data, map)))) assert.equal(row.station, 'st-0150')
  assert.equal(n, 4)
})
