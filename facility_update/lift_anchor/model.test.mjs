import assert from 'node:assert/strict'
import test from 'node:test'
import {landing,tracker} from './model.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {baseline,trace} from '../bearing/measure.mjs'

const end=(x,y)=>({point:[x,y,0],floor:y?'2F':'1F',paid:false})
const lift={from:end(2,0),to:end(2,3),directionId:'up',directionKnown:true,eligible:true,kind:'elevator'}
const xyz=i=>[i?2:0,i?3:0,0]
const grid={pitch:.1,level:i=>i?'2F':'1F',xyz,nearest:p=>+(p[1]>1.5),
  walk:(w,dx,dz)=>({...w,point:[w.point[0]+dx,w.point[1],w.point[2]+dz]})}
const probe=(a,path)=>({...a,point:path.at(-1),crossings:0})
const env={grid,probe,map:{pinned:true,scene:true,links:[lift]},prior,origin:end(0,0)}
const pose={level:'1F',length:80,w:{point:xyz(0),paid:-1,i:0},events:[],key:'',cost:0}
const heights=[0,.2,.65,.96,1.56,2.3,2.95,3.01,3.1,3.05]
const pause={heights,base:0,beam:[pose],events:0,incoming:[1,0]}
const other=l=>({...env,map:{...env.map,links:l}})

test('Height, a clear approach and a unique registered destination support a restart',()=>{
  const p=landing(pause,env)
  assert.ok(!landing({...pause,beam:[{...pose,length:40}]},env))
  assert.equal(p.level,'2F')
  assert.equal(p.events[0],lift)
  assert.equal(p.w.paid,-1)
  assert.deepEqual(p.w.point,lift.to.point)
  assert.deepEqual(pose.events,[])
})
test('A wall, reversed approach, fare crossing or transfer cannot be ignored',()=>{
  for(const walk of [w=>w,(...a)=>({...grid.walk(...a),paid:0}),(...a)=>({...grid.walk(...a),transferred:true})])
    assert.ok(!landing(pause,{...env,grid:{...grid,walk}}))
  assert.ok(!landing(pause,{...env,probe:()=>null}))
  assert.ok(!landing({...pause,incoming:[-1,0]},env))
  assert.ok(!landing({...pause,incoming:[0,0]},env))
  assert.ok(!landing({...pause,beam:[pose,{...pose,gate:{}}]},env))
})
test('No jump on missing pressure, opposite direction, an unresolved or ambiguous stop',()=>{
  for(const h of [heights.map(y=>-y),heights.map(y=>y/2),heights.slice(0,-2),
      [0,.4,1.6,.5,...heights],[0,NaN,...heights]])assert.ok(!landing({...pause,heights:h},env))
  for(const links of [[{...lift,eligible:false}],[{...lift,directionKnown:false}],[lift,{...lift,directionId:'other'}],
      [lift,{...lift,kind:'stairs'}],[lift,{...lift,kind:'escalator'}]])assert.ok(!landing(pause,other(links)))
})
test('The exit event waits for observed displacement. No past estimate is rewritten',()=>{
  const id=([x,y])=>Math.round(x*10)+900+(y?1000:0)
  const scene={...grid,level:i=>i>=1000?'2F':'1F',nearest:id,
    xyz:i=>[(i%1000-900)/10,i>=1000?3:0,0],
    walk:(w,dx,dz)=>{
      if(Math.abs(dz)>.001)return w
      const point=[w.point[0]+dx,w.point[1],0]
      return {...w,i:id(point),point}
    }}
  const args={...env,origin:end(-80,0),grid:scene}
  const stream=[]
  function push(dx,y){stream.push({ms:stream.length*500,delta:[dx,0],pressure:1000*Math.exp(-y/8434.5)})}
  for(let i=0;i<7;i++)push(0,0)
  for(let i=0;i<160;i++)push(.5,0)
  // Hold at the landing before motion so the older four-second replay has no walking evidence.
  for(let i=0;i<10;i++)push(0,0)
  for(const h of heights)push(0,h)
  const start=stream.length
  push(.5,3);push(.5,3)
  const b=trace(args,stream,baseline).path
  const t=tracker(args)
  const p=stream.map(s=>t.step(s))
  assert.ok(b.at(-1).pending)
  assert.deepEqual(p.slice(0,start),b.slice(0,start))
  assert.equal(t.rescues,1)
  assert.equal(p.filter(x=>x.event?.kind==='elevator').length,1)
  assert.equal(p.at(-1).floor,'2F')
  assert.deepEqual(trace(args,stream.slice(0,start),tracker).path,p.slice(0,start))
  const gap=stream.map((s,i)=>i===start-3?{...s,pressure:null}:s)
  assert.ok(trace(args,gap,tracker).path.at(-1).pending)
})
