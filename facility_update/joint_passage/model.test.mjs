import test from 'node:test'
import assert from 'node:assert/strict'
import {passage} from './model.mjs'
import {runArms,contrast} from './run.mjs'
import {interaction} from './merge.mjs'
import {history} from '../lift_history/model.mjs'
import {trial} from '../gate_memory/model.mjs'
import {pair} from '../lift_distance/model.mjs'
const prior={angle_rad:.255,speed_log:.097}
const shaft=[0,.32,.8,1.7,2.4,3.5,3.9,4,4,4,4]
const east=[.7,0],north=[0,.5]

function fixture(length=326.5){
  const pt=(id,x,y,z,paid=false)=>({id,point:[x,y,z],floor:y?1:0,paid})
  const a=pt(0,0,0,0),b=pt(1,length,0,0),c=pt(2,length,4,0),d=pt(3,length,4,5),e=pt(4,length+5,4,5,true),f=pt(5,length+18,4,5,true)
  const arcs=new Map()
  function edge(x,y,len,axis,kind='walk'){
    const z={id:x.id,a:x,b:y,len,axis,kind}
    if(kind!=='walk')z.link={kind,directionId:kind,eligible:true,directionKnown:true,from:{...x,axis},to:y,
      bankIndex:0,center:x.point.map((p,j)=>(p+y.point[j])/2)}
    arcs.set(x.id,[z])
  }
  edge(a,b,length,[1,0]);edge(b,c,0,null,'elevator');edge(c,d,5,[0,1]);edge(d,e,5,[1,0],'gate');edge(e,f,13,[1,0])
  const graph={at:o=>[a],next:x=>arcs.get(x.id)??[]}
  return {origin:a,graph,prior}
}
function sequence(heights=shaft){
  const xs=[]
  function add(delta,h){xs.push({ms:500*xs.length,delta,pressure:1000*Math.exp(-h/8434.5)})}
  for(let i=0;i<450;i++)add(east,0)
  for(const h of heights)add([0,0],h)
  for(let i=0;i<10;i++)add(north,4)
  for(let i=0;i<20;i++)add([.5,0],4)
  return xs
}
test('a recovered lift can be followed by a gate in the same causal stream',()=>{
  const xs=sequence(),m=passage(fixture())
  const events=[]
  for(const [i,x] of xs.entries()){
    const o=m.step(x)
    if(o.event){
      events.push(o.event.kind)
      assert.equal(m.diagnostic.historyLength,0)
      assert.equal(m.diagnostic.steps.length,0)
    }
    if(i<450+shaft.length)assert.equal(m.extra.length,0)
  }
  assert.deepEqual(events,['elevator','gate'])
  assert.equal(m.extra.length,1)
  assert.equal(m.attempts.length,1)
  assert.ok(m.beam[0].paid)
})
test('independent tracks can be interleaved without leaking a restored state',()=>{
  const a=passage(fixture()),b=passage(fixture()),other=passage(fixture())
  const one=sequence(),two=sequence(shaft.map(y=>0))
  for(const [i,x] of one.entries()){
    a.step(x)
    const p=b.step(two[i])
    assert.deepEqual(p,other.step(two[i]))
  }
  assert.equal(a.extra.length,1)
  assert.equal(b.extra.length,0)
})
test('one switch at a time exactly matches each pre-existing implementation',()=>{
  const r=fixture(),a=passage(r,{gate:false,lift:false}),b=passage(r,{lift:false}),c=passage(r,{gate:false})
  const baseline=history(r),g=trial(r),l=pair(r)
  for(const x of sequence()){
    assert.deepEqual(a.step(x),baseline.step(x))
    assert.deepEqual(b.step(x),g.step(x))
    assert.deepEqual(c.step(x),l.step(x)[1])
  }
  assert.deepEqual(c.extra,l.extra)
})
test('a later sample cannot influence the prefix or mutate observations',()=>{
  const r=fixture(),xs=sequence(),short=xs.slice(0,454),orig=structuredClone(xs)
  const a=runArms(r,short,true)
  const b=runArms(r,xs,true)
  for(const key of ['baseline','gate','lift','joint'])assert.deepEqual(a[key].path,b[key].path.slice(0,454))
  assert.deepEqual(orig,xs)
  assert.ok(!a.extra.length&&b.extra.length)
})
test('an invalid sample flushes stored evidence and an out-of-order sample is refused',()=>{
  const m=passage(fixture())
  for(const x of sequence().slice(0,450))m.step(x)
  assert.ok(m.diagnostic.steps.length)
  assert.throws(()=>m.step({ms:4,delta:east,pressure:1000}),/Nonconsecutive/)
  const q=m.step({ms:225000,delta:[NaN,0],pressure:1000})
  assert.ok(q.pending)
  assert.equal(m.diagnostic.anchor,null)
  assert.equal(m.diagnostic.historyLength,0)
  assert.equal(m.beam.length,0)
})
test('both corrections can lose or rescue hits independently of their net difference',()=>{
  const q=interaction({'0001':4,'0110':2,'1110':1,'1101':2,'0101':3,'0011':7,'1111':5})
  assert.equal(q.lost,1)
  assert.equal(q.onlyTogether,4)
  assert.equal(q.missedByJoint,3)
  assert.equal(q.gateWonButJointLost,2)
  assert.equal(q.liftWonButJointLost,2)
  assert.equal(q.gained,14)
  assert.equal(q.excess,q.joint+q.baseline-q.gate-q.lift)
})
test('no reference and a pending display are both failures, fare is stricter than distance',()=>{
  const p={point:[0,0,0],floor:1,paid:false}
  const r={truth:[p,p,null,p],events:[]}
  const u={path:[{...p,paid:true},{pending:true},p,p]}
  const h=contrast(r,{baseline:u,gate:u,lift:u,joint:u})
  assert.deepEqual(h.hit5,{'1111':2,'0000':2})
  assert.deepEqual(h.legal,{'1111':1,'0000':3})
})
