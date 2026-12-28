import test from 'node:test'
import assert from 'node:assert/strict'
import {prior} from '../floor_bank/experiment.mjs'
import {read} from '../terrain/measure.mjs'
import {Verify,Direction} from './model.mjs'

const origin={point:[0,0,0],floor:'1F',paid:false}
const away={...origin,point:[0,3,0],floor:'2F'}
test('A plateau is not an exit',()=>{
  const v=new Verify(origin,prior)
  const event={kind:'elevator',to:away}
  const wait={delta:[0,0]}
  for(let i=0;i<12;i++){
    const s=v.step({...away,ms:500*i,pending:false,event:i?null:event},wait)
    assert.ok(s.pending&&!s.event)
    assert.equal(s.floor,origin.floor)
  }
  const r={...away,ms:6000,point:[0,3,.6],pending:false}
  const first=v.step(r,{delta:[0,.6]})
  assert.equal(first.event,event)
  assert.equal(first.floor,'2F')
  assert.equal(v.step(r,wait).event,null)
})
test('Sideways steps cannot advance through a fare line',()=>{
  const v=new Verify(origin,prior)
  const q={...origin,paid:true,point:[0,0,4],pending:false}
  const event={kind:'gate',from:{axis:[1,0]},center:[0,0,0],to:q}
  assert.ok(v.step({...q,event},{delta:[0,.6]}).pending)
  assert.ok(v.step({...q,point:[-.4,0,4]},{delta:[-.4,0]}).pending)
  assert.equal(v.step({...q,point:[1.1,0,4]},{delta:[1.5,0]}).event,event)
})
test('Filtering keeps the measured distance across turns, pauses and angle wrap',()=>{
  const a=new Direction(prior)
  for(const v of [[-1,.01],[-1,-.03],[0,0],[0,1],[.2,.3],[-.6,.4]]){
    const w=a.update(v)
    assert.ok(Math.abs(Math.hypot(...w)-Math.hypot(...v))<1e-10)
    if(!Math.hypot(...v))assert.deepEqual(w,[0,0])
  }
})
test('Report matches the preceding release and both paired comparisons',()=>{
  const r=read('../exit_confirm/summary.json')
  assert.equal(r.checks,60)
  assert.equal(Object.keys(r.stations).length,99)
  const old=read('summary.json')
  for(const [k,v] of Object.entries(old.totals)){
    assert.deepEqual(r.totals[k.replace('_new','_raw').replace('_old','_base')],v)
  }
  for(const [k,v] of Object.entries(r.comparison)){
    const m=r.totals[k],b=r.totals[k.replace(/_(confirmed|course)$/,'_raw')]
    assert.equal(m.hit5-b.hit5,v.gained-v.lost)
    for(const [i,name] of r.keys.entries()){
      const total=Object.values(r.stations).reduce((a,x)=>a+(x[k]?.[i]??0),0)
      assert.equal(m[name],total)
    }
  }
})
