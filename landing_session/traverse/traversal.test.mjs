import test from 'node:test'
import assert from 'node:assert/strict'
import {DelayedWalk} from './delayed.mjs'

const from={point:[0,0,0],paid:false,floor:'G'}
const to={point:[10,-6,0],paid:false,floor:'B1'}
const link={kind:'stairs',from,to,directionKnown:true,provenance:'mapped'}
const back={...link,from:to,to:from}
function setup({wall=false,reverse=true}={}){
  const cfg={key:'test',links:reverse?[link,back]:[link],
    support:e=>({point:e.point,grounded:true,roundTrip:true}),
    open:end=>({point:end.point.slice(),paid:()=>false,walk:(a,b)=>wall&&b[0]>10.5?null:b})}
  const d=new DelayedWalk(cfg,{policy:'bothEnds',stride:true})
  // A controlled single stair, after sustained walking was already observed.
  const c={active:true,walking:true,entered:true,path:[{x:1,z:0}],link,
    sign:-1,run:10,dy:-6,y:0,along:9.9,start:0,peak:5.6}
  d.model={candidates:[c],step:(at,p)=>p.ms<3000?{state:'pending'}:{state:'arrived',link,end:to}}
  function tick(dx=0,h=5.6,extra={},paid=false){
    const seconds=d.clock+.5
    const e={seconds,heightM:-h,baseSeconds:0,pressureSeconds:seconds,pressureReady:true,updated:true,
      walking:false,axis:{quiet:dx===0,signed:0},...extra}
    return d.step({...from,afterPaid:paid},{ms:seconds*1000,delta:[dx,0],motion:dx?'moving':'stopped'},e)
  }
  for(let i=0;i<6;i++)assert.equal(tick().state,'pending')
  return tick
}
test('waiting without steps, even with a stale walking flag, cannot confirm',()=>{
  const tick=setup()
  for(let i=0;i<20;i++)assert.equal(tick(0,5.6,{walking:true}).state,'pending')
})
test('classifier may be late but can use only a floor path already observed',()=>{
  const tick=setup()
  for(let i=0;i<6;i++)assert.equal(tick(.4).state,'pending')
  tick();tick()
  const r=tick(0,5.6,{walking:true})
  assert.equal(r.state,'arrived')
  assert.equal(r.end.floor,'B1')
  assert.deepEqual(r.tail,Array.from({length:6},()=>[.4,0]))
})
test('no commitment after evidence expires or an unobserved turn',()=>{
  for(const delay of [1,9]){
    const tick=setup()
    for(let i=0;i<6;i++)tick(.4)
    if(delay===1)tick(0,5.6,{axis:{quiet:false,signed:0}})
    for(let i=0;i<delay;i++)tick()
    assert.equal(tick(0,5.6,{walking:true}).state,'pending')
  }
})
test('a wall on the upper or lower landing blocks use of the candidate',()=>{
  const tick=setup({wall:true})
  tick(.4)
  assert.equal(tick(.4).state,'unknown')
  assert.equal(tick(.4,5.6,{walking:true}).state,'unknown')
})
test('pressure clock interruption and fare conflicts cannot create a landing',()=>{
  for(const [e,paid] of [[{pressureSeconds:3}],[{baseSeconds:1}],[{pressureReady:false}],[{},true]]){
    const tick=setup()
    assert.equal(tick(.4,5.6,e,paid).state,'unknown')
    assert.equal(tick().state,'unknown')
  }
})
test('reverse needs a supported reverse link, walking, and pressure unwinding',()=>{
  for(const reverse of [true,false]){
    const tick=setup({reverse})
    for(let i=1;i<=14;i++)assert.equal(tick(-.6,5.6-.4*i,{walking:true,direction:1}).state,'pending')
    for(let i=0;i<3;i++)tick(0,0)
    const r=tick(0,0)
    assert.equal(r.state,reverse?'returned':'pending')
    if(reverse)assert.equal(r.end.floor,'G')
  }
})
test('nonmonotonic session clock is rejected',()=>{
  const tick=setup()
  assert.throws(()=>tick(0,5.6,{seconds:8}),/clock/)
})
