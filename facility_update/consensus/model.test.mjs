import test from 'node:test'
import assert from 'node:assert/strict'
import {Consensus,resolve,interval} from './model.mjs'
const prior={angle_rad:.25,speed_log:.10}
const origin={point:[0,0,0],floor:'B2',paid:false}
const a={point:[6,0,0],floor:'B2',paid:true}
const b={point:[12,4,0],floor:'B1',paid:true}
const gate={kind:'gate',from:{...origin,axis:[1,0]},to:{...a,axis:[1,0]},center:[3,0,0],bankId:'gate',eligible:true}
const stairs={kind:'stairs',from:a,to:b,eligible:true,directionKnown:true,physicalId:'S'}
const input=()=>Array.from({length:42},(_,i)=>({
    ms:i*500,delta:[i&&i<=12?.5:i>12&&i<=32?.3:0,0],
    pressure:1000*Math.exp(-Math.max(0,Math.min(4,(i-12)*.2))/8434.5)
}))
function engine(open=true,id='gate'){
  return (s,points)=>{
    if(!open||!points.length)return null
    const index=points.findIndex(q=>q[0]>=3)
    const hit=index>=0&&!s.paid
    return {points,point:points.at(-1),paid:hit||s.paid,crossings:+hit,
        hits:hit?[{index,bankId:id,point:[3,0,0]}]:[]}
  }
}
const evaluate=(links,probe=engine(),seq=input().slice(0,37),gates=[])=>resolve({links:[gate,...links]},origin,prior,probe,seq,gates)
test('Unknown gate, wrong fare, absent actual route or direction reject the landing',()=>{
  assert.equal(evaluate([stairs]).event,stairs)
  assert.equal(evaluate([stairs],engine(false)),null)
  assert.equal(evaluate([stairs],engine(true,'other')),null)
  assert.equal(evaluate([stairs],engine(true,null)),null)
  assert.equal(evaluate([{...stairs,directionKnown:false}]),null)
  assert.equal(evaluate([{...stairs,eligible:false}]),null)
  assert.equal(evaluate([stairs],engine(),undefined,[{bankId:'else'}]),null)
})
test('Nearby alternatives can yield a location with no facility ID',()=>{
  const other={...stairs,physicalId:'second',to:{...b,point:[12,4,.2]}}
  const q=evaluate([stairs,other])
  assert.equal(q.event,null);assert.equal(q.floor,b.floor);assert.equal(q.choices,2)
  assert([b,other.to].some(x=>x.point.every((p,i)=>p===q.point[i])))
  const far={...other,to:{...b,point:[12,4,2.6]}}
  assert.equal(evaluate([stairs,far]),null)
  assert.equal(evaluate([stairs,{...other,to:{...b,floor:'1F'}}]),null)
  assert.equal(evaluate([stairs,{...other,eligible:false}]),null)
})
test('Stable pressure and actual post-landing movement are required',()=>{
  const x=input()
  assert.equal(interval(x.slice(0,35)),null)
  assert.equal(evaluate([stairs],engine(),x.map(v=>({...v,pressure:null}))),null)
  const a=x.slice(0,37)
  a.at(-1).pressure=null
  assert.equal(evaluate([stairs],engine(),a),null)
  const probe=(s,path)=>s.floor==='B1'?null:engine()(s,path)
  assert.equal(evaluate([stairs],probe),null)
})
test('Direction of the pressure change cannot be substituted by the chosen route',()=>{
  const x=input().slice(0,37)
  assert.equal(evaluate([stairs],engine(),x.map(q=>({...q,pressure:1e6/q.pressure}))),null)
  assert.equal(evaluate([stairs],engine(),x.map(q=>({...q,pressure:1000}))),null)
})
test('Uncertain identity is not retroactively emitted and samples never change',()=>{
  const map={links:[gate,stairs,{...stairs,physicalId:'copy'}]}
  const run=x=>{
    const f=new Consensus(map,origin,prior,engine())
    return x.map(s=>f.step(s))
  }
  const x=input()
  const out=run(x)
  assert.deepEqual(out.slice(0,33),run(x.slice(0,33)))
  assert.equal(out.filter(q=>q.event?.kind==='stairs').length,0)
  assert.equal(out.filter(q=>q.spatial&&!q.event).length,1)
  assert.equal(out.at(-1).floor,'B1')
  assert.equal(out.at(-1).pending,false)
})
test('A single pressure spike, long silence or backward tick does not become a fix',()=>{
  const x=input()
  const f=new Consensus({links:[stairs,gate]},origin,prior,engine())
  assert(!x.map((s,i)=>f.step({...s,pressure:i===12?999.5:1000})).some(r=>r.spatial))
  assert.throws(()=>f.step(x[0]),RangeError)
  assert.equal(interval(x.slice(0,37).map((v,i)=>i>=15&&i<=32?{...v,pressure:null}:v)),null)
})
