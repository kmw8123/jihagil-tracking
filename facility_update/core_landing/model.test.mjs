import assert from 'node:assert/strict'
import test from 'node:test'
import {receipt,finish} from './model.mjs'
import {read} from '../terrain/measure.mjs'

const l={kind:'stairs',eligible:true,directionKnown:true,directionId:'up',
  from:{floor:'low'},to:{floor:'high',point:[0,3,0],paid:true}}
const p={level:'low',w:{paid:0},openFlight:{flights:[l]},events:[]}
const q={...p,level:'high',w:{point:[0,3,0],paid:0},key:'1'}
const stable=[3.03,3.08,3.05,2.96]
test('Arrival is held until height stabilizes even after walking past the landing',()=>{
  const held=receipt(p,q,500,[2.1,2.2,2.9,3])
  assert.equal(held.events.length,0)
  assert.equal(held.arrivalMark.link,l)
  const event=receipt(held,{...held,w:{point:[1.5,3,0],paid:0}},2000,stable)
  assert.equal(event.events[0],l)
  assert.equal(event.arrivalMark,null)
  assert.equal(event.openFlight,null)
  assert.equal(receipt(event,event,2500,stable).events.length,1)
  assert.equal(receipt(held,held,3501,stable).events.length,0)
})
test('Ambiguous, wrong direction, unpaid or ungrounded arrivals never emit',()=>{
  for(const flights of [[],[l,l],[{...l,directionKnown:false}],[{...l,eligible:false}],
      [{...l,from:{floor:'high'}}],[{...l,kind:'elevator'}]]){
    assert.equal(receipt({...p,openFlight:{flights}},q,500,stable).events.length,0)
  }
  for(const w of [{paid:-1,point:[0,3,0]},{paid:0,point:[0,3,1]},{paid:0,point:[0,4,0]}]){
    assert.equal(receipt(p,{...q,w},500,stable).events.length,0)
  }
  for(const field of ['gate','ride','transit','hold'])
    assert.equal(receipt(p,{...q,[field]:true},500,stable).events.length,0)
})
test('Numerical recheck requires motion, full original animation and agreement in 3D',()=>{
  const ride={s:{points:[[0,0,0],[1,2,3]]},t:.9}
  const end={done:true,p:[1,2,3],t:1}
  const nudge={done:false,p:[1,2,3-1e-8],t:1-1e-9}
  const run=(v,f)=>finish(f,ride,.1,[1,0],v,4)
  assert.equal(run(nudge,()=>end),end)
  for(const v of [end,{...nudge,t:.8},{...nudge,t:.99},{...nudge,p:[1,2,3.0001]}])
    assert.equal(run(v,()=>assert.fail()),v)
  for(const v of [{...end,p:[1,2.01,3]},nudge])assert.equal(run(nudge,()=>v),nudge)
})
test('Recovery and landing comparisons preserve input counts',()=>{
  const a=read('../core_landing/summary.json')
  const b=read('../core_recovery/summary.json')
  assert.equal(a.checks,12)
  for(const [k,s] of Object.entries(a.stats))for(const [id,t] of Object.entries(s)){
    const [cond,name]=id.split('_'),base=b.byMap[k][cond+(name==='smoothed'?'_continuous':'_raw')]
    assert.equal(t.points,base.points)
    assert.equal(t.before5,base.hit5)
    assert.equal(t.early,0)
    assert.equal(t.all,0)
  }
})
