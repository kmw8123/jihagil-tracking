import test from 'node:test'
import assert from 'node:assert/strict'
import {detect,corrected} from './capture.mjs'

const prior={angle_rad:.25,speed_log:.1}
const origin={point:[0,0,0],floor:'G',paid:'outside'}
const lane={id:'a',kind:'escalator',from:{...origin,point:[3,0,0],axis:[1,0]},
  to:{point:[21,-6,0],floor:'B1',paid:'outside',axis:[1,0]},path:[[3,0,0],[21,-6,0]]}
const probe=(s,path)=>({point:path.at(-1),paid:s.paid,crossings:0})
function walk(yaw=0,scale=1){
  return Array.from({length:44},(_,i)=>{
    const fall=Math.min(6,Math.max(0,i-4)/4)
    return {ms:i*500,pressure:1000*Math.exp(fall/8434.5),
      delta:i?[.75*scale*Math.cos(yaw),.75*scale*Math.sin(yaw)]:[0,0]}
  })
}
const run=(obs,all=[lane],f=probe)=>detect(origin,obs,prior,f,[lane],all)
test('prefix and full sequence agree and an admissible yaw error is corrected',()=>{
  const obs=walk(.25,Math.exp(.1))
  const hit=run(obs)
  assert(hit&&hit.ms>=14000)
  assert.deepEqual(hit,run(obs.slice(0,1+hit.ms/500)))
  const t=corrected(hit,obs,19000,probe)
  assert(Math.hypot(t.point[0]-28.5,t.point[2])<1e-6)
  assert.equal(t.floor,'B1')
})
test('barometric changes without steps, reversed and interrupted tracks are insufficient',()=>{
  for(const data of [walk(Math.PI),walk(0,0),walk().map(q=>({...q,pressure:1000})),
    walk().map(q=>({...q,pressure:1e6/q.pressure})),walk().filter(q=>q.ms!==4000),
    walk().map((q,i)=>i===20?{...q,pressure:null}:q)])assert.equal(run(data),null)
})
test('no leap through a gate, blocked approach, bad landing or indistinguishable neighbour',()=>{
  assert.equal(run(walk(),[lane,{...lane,id:'b',kind:'stairs'}]),null)
  assert.equal(run(walk(),[lane],()=>null),null)
  assert.equal(run(walk(),[lane],(s,t)=>({...probe(s,t),crossings:1})),null)
  assert.equal(run(walk(),[lane],(s,t)=>s.floor==='G'?probe(s,t):null),null)
})
test('pressure is relative to the actual start, not automatically the level of the first tread',()=>{
  const obs=walk().map((q,i)=>({...q,pressure:q.pressure*Math.exp(-Math.min(4,i)*.2/8434.5)}))
  const lower={...origin,point:[0,-.8,0]}
  assert.equal(detect(lower,obs,prior,probe,[lane],[lane],false),null)
  assert.ok(detect(lower,obs,prior,probe,[lane],[lane],true))
})
test('stable pressure before crossing the exit plane is not a completed descent',()=>{
  const obs=walk().map((q,i)=>({...q,delta:i>28?[0,0]:i===28?[.5,0]:q.delta}))
  assert.ok(detect(origin,obs,prior,probe,[lane],[lane],true,false))
  assert.equal(run(obs),null)
})
