import test from 'node:test'
import assert from 'node:assert/strict'
import {turn} from '../corridor_turn/model.mjs'
import {forward,both,doors,choose,support} from './model.mjs'

function layout(){
  const n=(id,x,y=0,z=0)=>({id,point:[x,y,z],floor:y?1:0,paid:false})
  const a=n(0,0),b=n(1,44),c=n(2,44,4),d=n(3,44,4,8),k=n(4,55)
  const span=(id,a,b,axis,len,kind='walk')=>({id,a,b,axis,len,kind,back:null})
  const u=span(0,a,b,[1,0],44)
  const li=span(1,b,c,null,0,'elevator')
  li.link={directionId:'up',eligible:true,directionKnown:true,kind:'elevator',from:b,to:c}
  const v=span(2,c,d,[0,1],8)
  const w=span(3,b,k,[1,0],11)
  w.back=span(4,k,b,[-1,0],11)
  w.back.back=w
  const graph={at:()=>[a],next:n=>n===a?[u]:n===b?[li,w]:n===k?[w.back]:n===c?[v]:[]}
  const input={graph,origin:a,prior:{angle_rad:.25,speed_log:.10}}
  const p={point:[41,0,0],arc:u,s:41,since:41,paid:false,speedSD:.1,queue:[],key:'',floor:0,cost:0}
  return {p,u,w,li,v,input,graph}
}
const profile=[.1,.32,.8,1.7,2.4,3.5,3.9,4,4,4,4]
function samples(heights,exit=[0,.5],count=80){
  const xs=[]
  const add=(delta,h)=>xs.push({ms:xs.length*500,pressure:h===null?null:1000*Math.exp(-h/8434.5),delta})
  for(let i=0;i<count;i++)add([.5,0],0)
  for(const h of heights)add([0,0],h)
  if(exit)for(let j=0;j<5;j++)add(exit,heights.at(-1))
  return xs
}
function run(make,xs){
  const f=make(layout().input)
  const path=xs.map(o=>f.step(o))
  return {path,count:f.attempts?.length,events:path.filter(q=>q.event).length}
}

test('corridor budget respects zone, direction and adjacency',()=>{
  const {p,u,li,graph}=layout()
  const ok=o=>doors(graph,{...p,...o},[1,0]).length
  assert.equal(ok({}),1)
  for(const m of [{floor:1},{paid:true},{since:1},{arrival:{}},{cross:{}},{lift:{}},{queue:[{}]},
    {arc:{...u,kind:'gate'}},{arc:{...u,kind:'stairs'}},{s:10},{speedSD:0}])assert.equal(ok(m),0)
  for(const d of [[-1,0],[0,1],[.05,0]])assert.equal(doors(graph,p,d).length,0)
  assert.equal(doors({next:()=>[]},p,[1,0]).length,0)
  for(const flag of ['observationOnly','simulationOnly','eligible','directionKnown']){
    const saved=li.link[flag]
    li.link[flag]=!saved
    assert.equal(ok({}),0)
    li.link[flag]=saved
  }
  li.b.paid=true
  assert.equal(ok({}),0)
})
test('distance overestimate requires a reversible connection on the same axis',()=>{
  const {p,w,graph}=layout()
  const q={...p,arc:w,s:3,point:[47,0,0]}
  assert.equal(doors(graph,q,[1,0]).length,0)
  assert.equal(doors(graph,q,[1,0],true)[0].sign,-1)
  w.back=null
  assert.equal(doors(graph,q,[1,0],true).length,0)
})
test('ambiguous direction, inconsistent histories and weak support all hold',()=>{
  const {p,graph,li}=layout()
  const s=support(graph,[p],[1,0],true,0)
  const out=z=>choose(z,profile,[0,.5],graph)
  assert.equal(out(s).e,li)
  assert.equal(out({...s,total:2}),undefined)
  assert.equal(out(support(graph,[p,{...p,key:'earlierFare'}],[1,0],true,0)),undefined)
  const alt={...li,link:{...li.link,directionId:'other'}}
  assert.equal(out({...s,list:[...s.list,{...s.list[0],e:alt}]}),undefined)
})
test('recovers after the first compatible outgoing step only',()=>{
  const xs=samples(profile)
  const r=run(forward,xs)
  assert.equal(run(turn,xs).events,0)
  assert.equal(r.count,1)
  assert.equal(r.events,1)
  assert.equal(r.path.at(-1).floor,1)
  assert.equal(r.path.findIndex(q=>q.event),80+profile.length)
  for(const n of [79,80,85,91,92])
    assert.deepEqual(r.path.slice(0,n),run(forward,xs.slice(0,n)).path)
})
test('pressure-only counterexamples, reversal, missing and incompatible exit',()=>{
  for(const heights of [Array(16).fill(0),[1,0,0,0],[.3,.6,1,1.2,1.2,1.2,1.2],
    profile.map(y=>-y),[.5,1,2,1,2,3,4,4,4,4],[.5,1,null,2,3,4,4,4,4],[...profile,...Array(121).fill(4)]]){
    assert.equal(run(both,samples(heights)).events,0)
  }
  for(const delta of [null,[0,-.5],[.5,0]])assert.equal(run(both,samples(profile,delta)).events,0)
})
test('identical sensor histories cannot verify whether a floor actually changed',()=>{
  const xs=samples(profile)
  const one=xs.map(o=>({...o,truth:'stationary'}))
  assert.deepEqual(run(forward,one),run(forward,xs))
  assert.equal(run(forward,one).events,1)
})
