import {history,previous,restore,simultaneous} from './model.mjs'
import {turn} from '../corridor_turn/model.mjs'
import {forward,both} from '../lift_reserve/model.mjs'
import {merge} from './merge.mjs'
import {get} from './run.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'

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


test('a full passage without the last approach state can still be recovered',()=>{
  const {p,graph}=layout()
  const move={beam:[p],h:0,delta:[.6,0]}
  const trace=[move,...Array(3).fill({...move,beam:[]})]
  const old=previous(graph,trace)
  assert.equal(old.length,1)
  const stop={list:[],total:0,old,heights:profile}
  assert.equal(restore(stop,[0,.5],graph).k,4)
  for(const delta of [[0,-.5],[0,0],[-.5,0]])assert.equal(restore(stop,delta,graph),undefined)
  assert.equal(previous(graph,trace.slice(0,2)).length,0)
  assert.equal(previous(graph,trace.map(t=>({...t,delta:[0,.6]}))).length,0)
  assert.equal(previous(graph,[move,...trace.slice(1).map(t=>({...t,delta:[-.6,0]}))]).length,0)
})
test('an incompatible approach in the last two seconds suppresses a replay',()=>{
  const {p,graph}=layout()
  const old=previous(graph,Array(4).fill({beam:[p],h:0,delta:[.6,0]}))
  assert.ok(old.length>1)
  old[0].list[0].p={...p,key:'other-fare-history'}
  assert.equal(restore({list:[],total:0,old,heights:profile},[0,.5],graph),undefined)
})

test('one shared prefix equals every separately replayed track, even after recovery',()=>{
  for(const count of [80,88,96]){
    const samplesIn=samples(profile,[0,.5],count)
    const input=layout().input
    const f=simultaneous(input)
    const tracks=[turn(input),forward(input),both(input),history(input,'early'),history(input)]
    for(const q of samplesIn){
      const out=f.step(q)
      for(const [j,c] of tracks.entries()){
        assert.deepEqual(out[j],c.step(q))
        assert.equal(c.beam.length,f.cases[j].t.beam.length)
      }
    }
  }
})
test('prefix and profile timing are preserved until the exit',()=>{
  const obs=samples(profile)
  const f=history(layout().input)
  const all=obs.map(o=>f.step(o))
  for(const n of [79,80,86,90,93]){
    const copy=history(layout().input)
    assert.deepEqual(obs.slice(0,n).map(q=>copy.step(q)),all.slice(0,n))
  }
  assert.equal(f.attempts.length,1)
  assert.equal(all.filter(q=>q.event).length,1)
})
test('previously unreported locations do not overwrite prior successes',()=>{
  for(const variant of ['base','fresh']){
    const d=merge(variant)
    assert.deepEqual(get(variant+'-summary.json'),d)
    for(const item of Object.values(d.all)){
      assert.equal(item.turn.audit.extraWrongGate,0)
      for(const trial of Object.values(item)){
        assert.ok(trial.audit.previous<=trial.audit.attempts)
        assert.equal(trial.audit.lost,0)
        assert.equal(item.turn.t.absent,trial.t.absent)
        assert.equal(item.turn.t.dead,trial.t.dead)
        assert.equal(trial.t.onTime,trial.t.correct5s)
      }
    }
  }
})
