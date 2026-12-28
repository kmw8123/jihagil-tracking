import test from 'node:test'
import assert from 'node:assert/strict'
import {disturb} from './run.mjs'
import {adjustment,eligible,verticalNear,reference} from './model.mjs'
import {passage} from '../joint_passage/model.mjs'

const n=(id,x)=>({id,point:[x,0,0],floor:0,paid:false})
const a=n(0,0),b=n(1,100)
const e={id:0,a,b,len:100,kind:'walk',axis:[1,0]}
const graph={at:()=>[a],next:p=>p===a?[e]:p===b?[{kind:'stairs'}]:[]}
const input={graph,origin:a,prior:{speed_log:.10,angle_rad:.25}}
const pt=(s,cost=0)=>({arc:e,floor:0,s,cost,queue:[],point:[s,0,0],key:'',paid:false})

test('a reachable vertical connector or conflicting zones prevent recalibration',()=>{
  assert.ok(!verticalNear(graph,pt(95)))
  assert.ok(verticalNear(graph,pt(96)))
  assert.ok(eligible(graph,[pt(20)]))
  assert.ok(!eligible(graph,[pt(20),{...pt(30),paid:true}]))
  assert.ok(!eligible(graph,[pt(20),{...pt(20),cross:{}}]))
  assert.ok(!eligible(graph,[{...pt(20),arrival:{}}]))
  assert.ok(!eligible(graph,[pt(96)]))
  assert.ok(!eligible(graph,[]))
})
test('a short or unstable vertical history never updates the offset',()=>{
  assert.equal(adjustment(Array(8).fill(.2),.4),0)
  assert.equal(adjustment(Array(9).fill(.5),.4),.04)
  assert.equal(adjustment(Array(9).fill(-.5),.4),-.04)
  assert.equal(adjustment(Array(9).fill(1.01),.4),0)
  for(const v of [.5,NaN,-2])assert.equal(adjustment(Array(8).fill(0).concat(v),.4),0)
})
test('signal replay has no floor labels, reuses errors in order and never alters its source',()=>{
  const xs=[0,1,2,3,4].map(i=>({ms:500*i,delta:i?[.5,0]:[0,0],pressure:1000,floor:91}))
  const copy=structuredClone(xs)
  const s=disturb(xs,[[[0,1,[.1,.2]]],[[4,0,[-.3]]]],0)
  assert.deepEqual(s.horizontal.map(x=>x.delta),[[0,0],[0,.5],[0,.5],[1.5,0],[0,.5]])
  assert.equal(s.counts.clipped,1)
  assert.equal(s.joint[3].pressure,1000)
  assert.deepEqual(s.barometer[2].delta,[.5,0])
  assert.equal(s.horizontal[2].pressure,1000)
  for(const v of s.joint)assert.deepEqual(Object.keys(v).sort(),['delta','ms','pressure'])
  assert.deepEqual(xs,copy)
})
test('the correction cannot change earlier observations or activate while stationary',()=>{
  const g=reference(input,.4),h=passage(input)
  const signal=(i,delta)=>({ms:500*i,delta,pressure:1000*Math.exp(-(i>0?.3:0)/8434.5)})
  for(let i=0;i<9;i++){
    const x=signal(i,[.6,0])
    assert.deepEqual(g.step(x),h.step(x))
  }
  assert.ok(g.diag.updates>0)
  const count=g.diag.updates
  for(let i=9;i<22;i++)g.step(signal(i,[0,0]))
  assert.equal(g.diag.updates,count)
  assert.throws(()=>reference(input,0))
})
