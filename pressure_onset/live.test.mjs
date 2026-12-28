import test from 'node:test'
import assert from 'node:assert/strict'
import { VerticalOnset } from './live.mjs'

function run(heights, lift=[], bases=[]) {
  const unit = new VerticalOnset()
  return heights.map((heightM, i) => {
    const seconds = (i+1)*.5
    const between = unit.update({seconds:seconds-.25, updated:false})
    assert(!between.liftOnset && !between.activeDirection && !between.onsetDirection)
    return unit.update({seconds,updated:true,heightM,liftDirection:lift[i]??0,
                        baseSeconds:heightM === null ? null : (bases[i]??.5)})
  })
}

const ramp = [...Array(20)].map((_, i)=>i*.25)

test('separate onset, progress and quiet landing', () => {
  for (const sign of [-1,1]) {
    const rows = run([...ramp,...Array(15).fill(5)].map(h => sign*h))
    assert.deepEqual(rows.map(v => v.onsetDirection).filter(Boolean),[sign])
    assert(rows.filter(v => v.activeDirection === sign).length > 4)
    assert.equal(rows.at(-1).activeDirection,0)
  }
})

test('a turn reverses only after sustained direction', () => {
  const stream = run([...ramp,...[...ramp].reverse()])
  assert.deepEqual(stream.map(v => v.onsetDirection).filter(Boolean),[1,-1])
  assert(!stream.slice(0,25).some(v => v.onsetDirection < 0))
})

test('same direction after stable platform gets its own onset', () => {
  const stream = run([...ramp, ...Array(10).fill(5), ...ramp.map(h=>h+5)])
  assert.deepEqual(stream.map(v => v.onsetDirection).filter(Boolean),[1,1])
})

test('missing reference and resets never bridge heights', () => {
  const h = [...Array(10).fill(0), ...Array(12).fill(3)]
  for (const out of [run(h,[],h.map(z => z===0 ? .5 : 5.5)),
                     run([...h.slice(0,10),null,...h.slice(10)]),
                     run([0,0,0,0,0,0,2,0,0,0,0,0])])
    assert(out.every(v=>!v.activeDirection && !v.onsetDirection))
})

test('diagnostic: two pulses following a smaller spike still cause a false onset', () => {
  // The first pattern exposed this issue. The second stays inside the upstream
  // 2.5 m jump guard. Both are retained to reproduce a known false direction.
  for (const low of [-1,0]) {
    const x = run([0,0,0,1,low,2,2,0,0,0,0,0])
    assert.deepEqual(x.filter(v=>v.onsetDirection).map(v=>v.seconds),[4])
    assert.equal(x.at(-1).activeDirection,0)
  }
})

test('pressureless lift episodes are coalesced, not erased', () => {
  const events = [1,1,0,0,1,0,0,0,1,-1,0,0,0,0,-1]
  const out = run(events.map(()=>null),events)
  assert.deepEqual(out.map(v=>v.liftOnset), [1,0,0,0,0,0,0,0,0,-1,0,0,0,0,-1])
  assert(out.every(v => !v.onsetDirection))
})

test('invalid or reversed clock cannot change a valid output', () => {
  const u = new VerticalOnset()
  const a = {seconds:.5, updated:true, heightM:0, baseSeconds:.5, liftDirection:1}
  assert.throws(()=>u.update({...a, seconds:1}))
  assert.throws(()=>u.update({...a, baseSeconds:.6}))
  assert.throws(()=>u.update({...a, heightM:NaN}))
  assert.equal(u.update(a).liftOnset,1)
  assert.throws(()=>u.update(a))
  assert.equal(u.update({...a,seconds:1}).liftOnset,0)
})

test('causal prefix and ignoring navigation labels', () => {
  const hi = run([...ramp, ...[...ramp].reverse()])
  const short = run(ramp)
  assert.deepEqual(hi.slice(0,ramp.length),short)
  const u = new VerticalOnset()
  assert.deepEqual(ramp.map((heightM,i)=> u.update({seconds:(i+1)/2, updated:true,
    heightM,baseSeconds:.5,liftDirection:0,target:9,floor:3,direction:-1})),short)
})
