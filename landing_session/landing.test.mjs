import {test} from 'node:test'
import assert from 'node:assert/strict'
import {Landing} from './landing.mjs'
const p=[0,0,0]
function stairs({run=6,h=4,floor='1F',kind='stairs',x=0,...flags}={}){
  const from={point:[x,0,0],floor:'B1',paid:false}
  const to={point:[run,h,0],floor,paid:false}
  return {from,to,kind,points:[from.point,to.point],directionKnown:true,...flags}
}
const support=end=>({grounded:true,point:end.point,roundTrip:true})
const open=at=>({point:at.point,paid:()=>at.paid,walk:(_,q)=>q})
function trial(links,change=()=>{},config={},options={}){
  const model=new Landing({links,support,open,...config},options)
  const rows=[]
  for(let i=1;i<=22;i++){
    const seconds=i*.5,ms=seconds*1000
    const f=Math.min(1,Math.max(0,(i-6)/12))
    const at={point:p,paid:false,floor:'B1',usable:true}
    const e={updated:true,seconds,heightM:4*f,direction:f>.38&&f<1?1:0,pressureReady:true,pressureSeconds:seconds,
      baseSeconds:1.5,liftDirection:0,liftEvents:[]}
    const packet={ms,motion:f>0&&i<=18?'moving':'stopped',delta:[i>6&&i<=18?.5:0,0]}
    change(i,e,packet,at)
    const q=model.step(at,packet,e)
    rows.push(q)
    if(q.state==='arrived')break
  }
  return rows
}
const none=rows=>assert(!rows.some(r=>r.state==='arrived'))
test('arrival requires new stable height samples; downward and upward work',()=>{
  for(const dir of [-1,1]){
    const rows=trial([stairs({h:dir*4,floor:dir===1?'1F':'B2'})],(i,e)=>{
      e.heightM*=dir;e.direction*=dir
    })
    assert(rows.some(r=>r.state==='pending'))
    assert.equal(rows.at(-1).state,'arrived')
    assert(rows.length>=19)
  }
})
test('passing the entrance, wrong sign, reversal and sideways travel are insufficient',()=>{
  none(trial([stairs()],(i,e)=>{e.heightM=0;e.direction=0}))
  none(trial([stairs()],(i,e)=>{e.heightM*=-1;e.direction*=-1}))
  none(trial([stairs()],(i,e,s)=>{if(i>=11)s.delta[0]*=-1}))
  none(trial([stairs()],(i,e,s)=>s.delta.reverse()))
})
test('an unexpected fare change, wall, unsupported arrival or same-floor step cannot open a path',()=>{
  none(trial([stairs()],(i,e,s,a)=>a.paid=true))
  none(trial([stairs()],(i,e,s,a)=>{if(i>=7)a.usable=false}))
  none(trial([stairs()],(i,e,s,a)=>{if(i===9)a.afterPaid=true}))
  none(trial([stairs({x:.8})],undefined,{open:at=>({...open(at),walk:()=>null})}))
  none(trial([stairs()],undefined,{support:end=>({...support(end),roundTrip:end.floor==='B1'})}))
  none(trial([stairs({floor:'B1'})]))
  const gate=stairs();gate.to.paid=true
  none(trial([gate]))
})
test('never join a pressure reference across an outage, never silently resume old floor',()=>{
  const rows=trial([stairs()],(i,e)=>{if(i>=15)e.baseSeconds=7.5})
  assert.equal(rows.at(-1).state,'unknown')
  none(trial([stairs()],(i,e)=>{if(i>=15)e.pressureReady=false}))
})
test('one pressure slot may drop if the same reference and horizontal motion survive',()=>{
  const rows=trial([stairs()],(i,e)=>{if(i===15){e.pressureReady=false;e.heightM=null;e.pressureSeconds=null}})
  assert.equal(rows.at(-1).state,'arrived')
})
test('unverified directions only in a separately labelled map diagnostic',()=>{
  const link=stairs({kind:'escalator',directionKnown:false})
  none(trial([link]))
  assert.equal(trial([link],undefined,{},{diagnostic:true}).at(-1).state,'arrived')
  none(trial([stairs({simulationOnly:true})]))
  none(trial([stairs({provenance:'inferred'})]))
})
function elevator(i,e,s){
  s.motion='stopped';s.delta=[0,0]
  if(i===16){
    e.liftDirection=1
    e.liftEvents=[{direction:1,decisionTime:7.5,deliveredMs:8000}]
  }
}
test('learned elevator alarm has seconds for decision, milliseconds for delivery',()=>{
  const link=stairs({kind:'elevator',run:0})
  assert.equal(trial([link],elevator).at(-1).state,'arrived')
  none(trial([link],(i,e,s)=>s.delta=[0,0]))
  none(trial([link],(i,e,s)=>{elevator(i,e,s);if(i===16)e.liftEvents[0].decisionTime=10}))
})
test('ambiguity and intermediate lift stops cannot select a destination',()=>{
  const link=stairs({kind:'elevator',run:0})
  none(trial([link,stairs({kind:'elevator',run:0,h:8,floor:'2F'})],elevator))
  none(trial([stairs(),stairs({floor:'2F'})]))
})
test('remaining stair distance cannot disappear on a pressure plateau',()=>{
  none(trial([stairs({run:9})]))
})
test('mismatched input clock fails before opening a link',()=>{
  assert.throws(()=>trial([stairs()],(i,e)=>{if(i===7)e.seconds+=.5}),/Unsynchronised/)
})
