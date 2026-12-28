import test from 'node:test'
import assert from 'node:assert/strict'
import {load} from '../gate_timing/audit.mjs'
import {merge} from './merge.mjs'

const r=merge()
test('one observed pressure record stays a hybrid test across both inputs and all 46 directions',()=>{
  assert.deepEqual(r,load('../pressure_walk/summary.json'))
  assert.ok(r.synthetic&&!r.fieldVerified)
  assert.equal(r.meta.samples,2881)
  assert.equal(r.meta.points,75)
  assert.equal(r.meta.metres,3.5366)
  for(const b of Object.values(r.results)){
    assert.deepEqual(b.all.stats,{above45:68229,above135:13857,ticks:171076})
    assert.equal(Object.keys(b.directions).length,46)
    for(const kind of ['raw','slow','fast']){
      const t=b.all[kind].t
      assert.equal(t.hit5+t.missed+t.absent+t.wrongFloor+t.wrongXY+t.both,171076)
      assert.equal(t.absent,8353)
      assert.equal(t.rides,645)
      assert.equal(t.runs,281)
      assert.ok(t.hit3<=t.hit5)
      assert.equal(t.dropped,t.recovered+t.open)
    }
  }
})

test('retain the deteriorations after slow correction by station and facility, including each partition',()=>{
  const b=r.results.noisy
  assert.deepEqual(b.all.slow.change,{gained:57621,lost:3172,better:253,worse:16,same:12})
  const lostByGroup={
    ddp_elevator:[3,981],ddp_stairs:[1,295],
    wangsimni_elevator:[8,1499],wangsimni_stairs:[4,397]
  }
  for(const [key,expected] of Object.entries(lostByGroup)){
    const c=b.groups[key].slow.change
    assert.deepEqual([c.worse,c.lost],expected)
  }
  assert.deepEqual(Array.from({length:6},(_,i)=>{
    const groups=load('../pressure_walk/part'+i+'.json').groups.noisy
    return Object.values(groups).reduce((sum,x)=>sum+x.slow.change.worse,0)
  }),[0, 3, 4, 2, 4, 3])
})

test('faster adaptation can raise clean hit rate while reducing correct arrivals and noisy accuracy',()=>{
  const a=r.results.clean.all,b=r.results.noisy.all
  assert.deepEqual([a.raw,a.slow,a.fast].map(q=>[q.t.hit5,q.t.all]),[[83833,83],[140911,210],[144013,201]])
  assert.deepEqual([b.raw,b.slow,b.fast].map(q=>[q.t.hit3,q.t.hit5,q.t.onTime,q.t.all]),
    [[74299,79474,278,74],[123722,133923,491,185],[122525,132938,462,170]])
  assert.ok(b.slow.t.missed<b.raw.t.missed&&b.slow.t.wrongXY>b.raw.t.wrongXY)
  assert.ok(b.slow.t.jumps>b.raw.t.jumps)
  assert.equal(b.slow.t.gateWrong,b.raw.t.gateWrong)
})
