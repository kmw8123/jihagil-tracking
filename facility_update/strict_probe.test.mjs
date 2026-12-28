import test from 'node:test'
import assert from 'node:assert/strict'
import {strictMobile, strictPC} from './strict_probe.mjs'
import {surface} from './surface.mjs'
import {pcProbe} from './pc_surface.mjs'
import {endpoint, gatePair} from './maps/shared.mjs'

const p = (x, z = 0) => [x, 0, z]
const start = (x, z, paid) => ({point: p(x, z), paid, floor: 'B1'})
function gate(id, z = 0, opts = {}) {
  const {from = false, to = true, oneWay = false, floor = 'B1', ...extra} = opts
  return gatePair({bankId: id, effectiveWidth: .7, ...extra},
    endpoint(p(-1, z), floor, from), endpoint(p(1, z), floor, to), oneWay, () => true)
}
function mobile(from = false, to = true) {
  return {probe(s) {
    let paid = s.paid
    return {point: s.point, paid: () => paid, walk(a, b) {
      if (b[0] > 4) return null
      if (Math.abs(b[0]) > 1e-7) paid = b[0] > 0 ? to : from
      return b
    }}
  }}
}
function check(original, traced, origin, path) {
  const expected = original(origin, path)
  const actual = traced(origin, path)
  if (!expected) {
    assert.equal(actual, null)
    return null
  }
  const {hits, ...rest} = actual
  assert.deepEqual(rest, expected)
  assert.equal(hits.length, expected.crossings)
  return hits
}

test('Only the gate at the fare change is hit. Reversal, repeated points and failed walks', () => {
  const cfg = mobile()
  const links = [...gate('nearby', .61), ...gate('other-level', 0, {floor: 'B2'}), ...gate('actual')]
  const probe = strictMobile(cfg, {links})
  const s = start(-1, 0, false)
  const hits = check(surface(cfg), probe, s, [p(0), p(0), p(1), p(0), p(-1)])
  assert.deepEqual(hits.map(h => [h.bankId, h.index]), [['actual', 2], ['actual', 4]])
  for (const h of hits) assert.ok(Math.abs(h.point[0]) < 1e-7)
  assert.deepEqual(check(surface(cfg), probe, s, [p(0), p(-1)]), [])
  assert.equal(check(surface(cfg), probe, s, [p(1), p(5)]), null)
  assert.deepEqual(check(surface(cfg), probe, s, []), [])
})

test('A transfer between string fare zones is directional and lane-specific', () => {
  const opts = {from: 'line2', to: 'shinbundang'}
  const cfg = mobile(opts.from, opts.to)
  const links = [...gate('wrong', 0, {from: 'outside', to: opts.to}),
    ...gate('transfer', 0, {...opts, oneWay: true})]
  const probe = strictMobile(cfg, {links})
  const hits = probe(start(-1, 0, opts.from), [p(1), p(-1)]).hits
  assert.deepEqual(hits.map(h => h.bankId), ['transfer', null])
})

test('Interchange offset passages are open, intervening posts and ambiguous matches stay unresolved', () => {
  const cfg = mobile(), offsets = {laneOffsetsM: [-1.43, 0, 1.43]}
  const link = gate('bank', 0, offsets)
  for (const [z, expected] of [[1.43, 'bank'], [-1.43, 'bank'], [0, 'bank'], [.75, null]]) {
    const hit = strictMobile(cfg, {links: link})(start(-1, z, false), [p(1, z)]).hits[0]
    assert.equal(hit.bankId, expected)
  }
  const probe = strictMobile(cfg, {links: [...link, ...gate('other', 0, offsets)]})
  assert.equal(probe(start(-1, 0, false), [p(1)]).hits[0].bankId, null)
})

const app = {stationFloorLabel: (_, f) => f}
const rawBank = (z, extra = {}) => ({lane: p(0, z), normal: [1, 0],
  a: p(0, z - 2), b: p(0, z + 2), body: 1, width: .8, ...extra})
function grid(origin, gates, entryId) {
  return {data: {gates}, pitch: .35, nearest: () => 0, xyz: () => origin.point,
    floor: () => origin.floor, walk(w, dx, dz) {
      const point = p(w.point[0] + dx, w.point[2] + dz)
      return {...w, point, paid: point[0] >= 0 ? entryId : -1}
    }}
}
const pcLinks = [...gate('A', 2, {bankIndex: 0}), ...gate('B', 0, {bankIndex: 1})]
test('PC entry uses the engine index and physical gate. Exit does not use the prior entry index', () => {
  const banks = [rawBank(2), rawBank(0)]
  for (const [x, paid, index] of [[-1, false, 0], [1, true, 1]]) {
    const s = start(x, 0, paid), data = grid(s, banks, 1)
    const hits = check(pcProbe(app, data), strictPC(app, data, {links: pcLinks}), s, [p(0), p(-x)])
    assert.deepEqual(hits, [{bankId: 'B', index, point: p(0)}])
  }
})

test('An index alone cannot authorise a crossing. Respect physical apertures and unresolved overlaps', () => {
  const s = start(-1, 0, false)
  for (const [banks, id, expected] of [
    [[rawBank(2), rawBank(0)], 0, null],
    [[rawBank(0), rawBank(0)], 1, null],
    [[rawBank(2), rawBank(0, {posts: [-1, 0, 1]})], 1, null],
    [[rawBank(2), rawBank(0, {posts: [-1, 1]})], 1, 'B'],
    [[rawBank(2), rawBank(0), rawBank(0)], 1, null]
  ]) {
    const data = grid(s, banks, id)
    const hits = check(pcProbe(app, data), strictPC(app, data, {links: pcLinks}), s, [p(1)])
    assert.equal(hits[0].bankId, expected)
  }
})

// Optional local integration. No station coordinates are written or logged.
test('Registered banks replay with the original application engines', {
  skip: !process.env.FACILITY_PROBE_REAL
}, async t => {
  const {stations} = await import('./stations.mjs')
  const {extended} = await import('./maps/pc.mjs')
  const {fileURLToPath} = await import('node:url')
  const root = fileURLToPath(new URL('../../station-guide/', import.meta.url))
  let n = 0
  function inspect(map, original, traced) {
    let count = 0, matched = 0, held = 0, failed = 0
    for (const g of map.links) {
      if (g.kind !== 'gate' || !g.eligible) continue
      count++
      const path = [g.center, g.to.point]
      const hits = check(original, traced, g.from, path)
      if (!hits || hits.length !== 1) { failed++; continue }
      if (!hits[0].bankId) { held++; continue }
      assert.equal(hits[0].bankId, g.bankId)
      assert.ok([0, 1].includes(hits[0].index))
      matched++
    }
    n++
    t.diagnostic(JSON.stringify({station: map.station, count, matched, held, failed}))
    assert.ok(matched > 0)
  }
  await stations((map, original, cfg) => inspect(map, original, strictMobile(cfg, map)))
  for await (const row of extended(root, 'st-0150', (a, d, m) =>
    inspect(m, pcProbe(a, d), strictPC(a, d, m)))) assert.equal(row.station, 'st-0150')
  assert.equal(n, 4)
})
