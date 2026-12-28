import test from 'node:test'
import assert from 'node:assert/strict'
import {History} from './history.mjs'
import {Recovery} from './recovery.mjs'
import {Guarded} from './guarded.mjs'
import {crossing,inject} from './challenge.mjs'
import {scenes,signal} from './scenes.mjs'
const prior={angle_rad:.25,speed_log:.1}
const foot=(x,y=0,paid=false)=>({point:[x,y,0],axis:[1,0],floor:y?'G':'B1',paid})
const gate={kind:'gate',from:foot(4),to:foot(6,0,true),center:[5,0,0],bankId:'G',eligible:true}
const stair={kind:'stairs',from:foot(0),to:foot(8,4),physicalId:'S',eligible:true}
const cabin={...stair,kind:'elevator',physicalId:'E',to:foot(3,4)}
function probe(id){
  return (start,path)=>{
    const i=path.findIndex(x=>x[0]>=5)
    const fare=id!==undefined&&!start.paid&&start.point[0]<5&&i>=0
    return {points:path,point:path.at(-1)??start.point,crossings:+fare,paid:fare||start.paid,
             hits:fare?[{bankId:id,index:i,point:[5,0,0]}]:[]}
  }
}
function replay(Type,map,origin,pr,x){
  const model=new Type(map,origin,prior,pr)
  return x.map(s=>model.step(s))
}
const steps=values=>values.map((a,i)=>({ms:i*500,delta:Array.isArray(a)?a:[a,0],pressure:1000}))
const straight=steps([0,...Array(17).fill(.5)])
test('Reject jumps, reverse time, high speeds and nonfinite input',()=>{
  const m=new History({links:[gate]},foot(0),prior,probe('G'))
  for(const x of [{ms:1,delta:[0,0]},{ms:0,delta:[0,2]},{ms:0,delta:[0,NaN]}])
    assert.throws(()=>m.step(x),RangeError)
  m.step(straight[0])
  assert.throws(()=>m.step(straight[0]),RangeError)
})
test('Gate requires a uniquely identified actual crossing',()=>{
  for(const key of ['G','nearby',null,undefined]){
    const q=replay(History,{links:[gate]},foot(0),probe(key),straight).filter(p=>p.event)
    assert.equal(q.length,+(key==='G'))
    if(q.length)assert(q[0].ms>5000)
  }
})
test('No unauthorised, opposite-side or one-of-two ambiguous attachments',()=>{
  for(const links of [[{...gate,eligible:false}],[{...gate,from:foot(4,0,true)}]]){
    assert(!replay(History,{links},foot(0),probe('G'),straight).some(p=>p.event))
  }
  const map={links:[stair,{...stair,physicalId:'S2'}]}
  const s=[...scenes(map,probe())][0]
  assert(!replay(History,map,s.origin,probe(),signal(s,'clean')).some(p=>p.event))
})
test('A turn after crossing is still attributed to that bank; earlier samples stay unchanged',()=>{
  const turn=steps([0,...Array(11).fill(.5),...[1,2,3,4,5].map(()=>[0,.5])])
  const run=x=>replay(History,{links:[gate]},foot(0),probe('G'),x)
  const full=run(turn)
  assert(full.at(-1).paid)
  assert.equal(full.filter(q=>q.event).length,1)
  assert.deepEqual(full.slice(0,12),run(turn.slice(0,12)))
  assert(!run(steps([0,...Array(9).fill(.5),-.5,-.5,-.5])).some(p=>p.event))
})
test('Short pressure dropout waits for real samples and does not rewrite history',()=>{
  const map={links:[stair]},pr=probe(),s=crossing([...scenes(map,pr)][0],pr)
  const {observations:x}=inject(s,'shortGap')
  const run=a=>replay(History,map,s.origin,pr,a)
  const q=run(x),i=q.findIndex(e=>e.event)
  assert(i>=s.crossed[0]);assert(x.slice(i-4,i+1).every(e=>e.pressure))
  assert.deepEqual(q.slice(0,i),run(x.slice(0,i)))
  assert(!replay(Guarded,map,s.origin,pr,x).some(y=>y.event))
  assert(!run(x.map(e=>({...e,pressure:null}))).some(y=>y.event))
})
test('A walk-out after a stair, and elevator with no cabin walking',()=>{
  for(const l of [stair,cabin]){
    const map={links:[l]},pr=probe(),s=crossing([...scenes(map,pr)][0],pr)
    const {observations:x}=inject(s,'moving')
    if(l===cabin)assert(x.slice(0,s.crossed[0]+1).every((q,i)=>s.truth[i].category!=='elevator'||!q.delta[0]))
    const result=replay(Recovery,map,s.origin,pr,x)
    assert.equal(result.filter(r=>r.event).length,1)
    assert.equal(result.at(-1).floor,'G')
    assert(Math.abs(result.at(-1).point[0]-s.truth.at(-1).point[0])<.01)
  }
})
test('Partial return is timed at the entrance, not the test start point',()=>{
  const map={links:[stair]},pr=probe()
  const z=[...scenes(map,pr)].find(s=>s.category==='partial')
  const s=crossing(z,pr)
  assert(s.settled[0]<z.settled)
  const q=replay(History,map,s.origin,pr,signal(s,'clean'))
  assert.equal(q.at(-1).pending,false)
  assert(!q.some(r=>r.event))
  assert(q.findIndex(r=>r.levelReturn)>=s.settled[0])
})
test('Brief pressure flutter recovers only on a verified same-level walk',()=>{
  const x=straight.map((q,i)=>({...q,pressure:i===6?999.89:1000}))
  for(const pr of [probe(),()=>null]){
    const q=replay(History,{links:[]},foot(0),pr,x)
    assert(q[6].pending)
    assert.equal(q.at(-1).pending,!pr(foot(0),[]))
    assert(q.every(p=>!p.event))
  }
})
