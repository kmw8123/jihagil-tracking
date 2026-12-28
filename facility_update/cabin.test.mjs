import test from 'node:test'
import assert from 'node:assert/strict'
import {Cabin} from './cabin.mjs'
import {History} from './history.mjs'
const prior={angle_rad:.25,speed_log:.10}
const start={point:[0,0,0],floor:'B2',paid:true}
const a={point:[6,0,0],floor:'B2',paid:true}
const b={point:[6,4,0],floor:'B1',paid:true}
const car={kind:'elevator',from:a,to:b,eligible:true,physicalId:'cab'}
const other={kind:'escalator',from:{...a,point:[7,0,0]},to:{...b,point:[12,4,0]},eligible:true,physicalId:'esc'}
function walk(start,path){return {paid:start.paid,crossings:0,point:path.at(-1)??start.point}}
function stream(){
  return Array.from({length:35},(_,i)=>{
    const h=i<12?-.02*i:-.24+Math.min(i-12,10)*.4
    return {ms:i*500,delta:[i>0&&i<=12?.5:0,0],pressure:1000*Math.exp(-h/8434.5)}
  })
}
function run(seq,links=[car],probe=walk,Type=Cabin){
  const tracker=new Type({links},start,prior,probe)
  return seq.map(s=>tracker.step(s))
}
test('Separate drift during walking from height accumulated during a stop',()=>{
  const obs=stream()
  const q=run(obs)
  assert.equal(run(obs,[car],walk,History).at(-1).pending,true)
  assert.equal(q.filter(p=>p.event).length,1)
  assert.equal(q.at(-1).floor,'B1')
  assert(q.findIndex(p=>p.event)>=26)
  assert.deepEqual(run(obs.slice(0,24)),q.slice(0,24))
})
test('Withhold ambiguous escalators, blocked entrances, wrong height or disabled lifts',()=>{
  for(const [links,probe] of [[[car,other],walk],[[car],()=>null],[[{...car,eligible:false}],walk],
       [[{...car,to:{...b,point:[6,-4,0]}}],walk],[[car,{...car,physicalId:'duplicate'}],walk]]){
     assert(!run(stream(),links,probe).some(q=>q.event))
  }
})
test('No height lock when moving away, returning early or lacking pressure',()=>{
  const x=stream()
  for(const obs of [x.map(r=>({...r,pressure:null})),
    x.map((r,i)=>i>12?{...r,delta:[.4,0]}:r),
    x.map((r,i)=>i>18?{...r,pressure:1000}:r)])
      assert(!run(obs).some(q=>q.event))
})
