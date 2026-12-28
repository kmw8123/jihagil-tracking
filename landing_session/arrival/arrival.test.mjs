import {test} from 'node:test'
import assert from 'node:assert/strict'
import {Landing} from '../landing.mjs'
import {Arrival} from './arrival.mjs'
import {exitUnit} from './session.mjs'

const from={point:[0,0,0],floor:'B1',paid:false}
const to={point:[8,4,0],floor:'1F',paid:false}
const stair={kind:'stairs',from,to,points:[from.point,to.point],directionKnown:true,provenance:'survey'}
const support=end=>({grounded:true,point:end.point,roundTrip:true})
const open=at=>({point:at.point,paid:()=>at.paid,walk:(_,q)=>q})
function replay(change=()=>{},links=[stair],Detector=Arrival){
  const model=new Detector({links,support,open},{stride:true,policy:'bothEnds'})
  const rows=[]
  for(let i=1;i<=40;i++){
    const seconds=i/2,u=Math.min(1,Math.max(0,(i-6)/20))
    const at={...from,usable:true,afterPaid:false}
    const e={updated:true,seconds,heightM:4*u,direction:u>.375&&u<1?1:0,pressureReady:true,pressureSeconds:seconds,
      baseSeconds:1.5,liftDirection:0,liftEvents:[],walking:i>6&&i<=28}
    const packet={ms:i*500,motion:e.walking?'moving':'stopped',delta:[e.walking?(i>=25?.25:.64):0,0]}
    change(i,e,packet,at)
    rows.push(model.step(at,packet,e))
  }
  return rows
}
const arrivals=rows=>rows.filter(x=>x.state==='arrived')
const none=rows=>assert.equal(arrivals(rows).length,0)

test('a measured overshoot can survive until height settles without using a future step',()=>{
  none(replay(undefined,undefined,Landing))
  const rows=replay()
  const q=arrivals(rows)
  assert.equal(q.length,1)
  assert(q[0].recoveredEnd)
  assert.equal(q[0].link,stair)
  assert.deepEqual(q[0].tail,[[.25,0],[.25,0]])
  assert(rows.indexOf(q[0])>=27)
  const changed=replay((i,e)=>{if(i>=29)e.heightM=0})
  assert.deepEqual(rows.slice(0,28),changed.slice(0,28))
})
test('outage, reversal, changing fare zone, false level and persistent drift cannot authorize a floor',()=>{
  for(const f of [(e,p)=>{p.delta[0]*=-1},(e,p,a)=>{a.afterPaid=true},e=>{e.baseSeconds=20},
    e=>{e.pressureReady=false},(e,p)=>{p.motion='missing'},e=>{e.direction=-1},(e,p)=>{p.delta=[0,1]}])
    none(replay((i,...a)=>{if(i===21)f(...a)}))
  none(replay((i,e)=>{e.heightM*=.5}))
  none(replay((i,e)=>{e.heightM=0}))
  none(replay((i,e)=>{e.walking=false}))
  none(replay((i,e,p)=>{if(e.walking)p.delta[0]=.64})) // 6.08 m excess, over the bound
  none(replay((i,e,p)=>{p.delta[0]*=1.6}))
})
test('do not rescue unverified geometry or choose between physical peers',()=>{
  for(const f of [{directionKnown:false},{provenance:'inferred'},{simulationOnly:true}])
    none(replay(undefined,[{...stair,...f}]))
  none(replay(undefined,[stair,{...stair}]))
})
test('a tail must be traversable without changing fare or cutting a wall',()=>{
  const create=walk=>({open:end=>({...open(end),walk})})
  const steps=[[.3,0],[.1,.2]]
  const unit=exitUnit('A',to,create((_,q)=>q),steps)
  assert(Math.abs(unit.point[0]-8.4)<1e-6)
  assert.equal(exitUnit('A',to,create(()=>null),steps),null)
  assert.equal(exitUnit('A',to,create((_,q)=>[q[0],7,q[2]]),steps),null)
  let paid=false
  const gate={open:end=>({...open(end),paid:()=>paid,walk:(_,q)=>{paid=true;return q}})}
  assert.equal(exitUnit('A',to,gate,steps),null)
})

import {Confirmation} from './confirm.mjs'
import {LastArrival} from './late.mjs'
test('the final two seconds must settle, even for the regular stair branch',()=>{
  const delta=(i,e,p)=>{p.delta[0]=i>6&&i<=26?.4:0}
  const a=arrivals(replay(delta,undefined,LastArrival))
  assert.equal(a.length,1)
  const b=arrivals(replay(delta,undefined,Confirmation))
  assert.equal(b.length,1)
  assert.equal(b[0].confirmedAfter,1)
  for(const f of [(e,p)=>{p.motion='missing'},e=>{e.baseSeconds++},e=>{e.pressureReady=false},
     (e,p,a)=>{a.afterPaid=true},e=>{e.direction=-1},e=>{e.heightM=3.3}]){
    none(replay((i,e,p,a)=>{delta(i,e,p);if(i===29)f(e,p,a)},undefined,Confirmation))
  }
  none(replay((i,e,p)=>{delta(i,e,p);e.heightM*=.9},undefined,Confirmation))
})
