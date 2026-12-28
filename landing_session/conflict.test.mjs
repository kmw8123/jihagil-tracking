import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Landing} from './landing.mjs'
import {stationaryDisplay} from './walk.mjs'
import {Locomotion,features} from './locomotion.mjs'
import {TimeModel} from '../temporal_live/live.mjs'

const end=(x,floor='G',y=0)=>({point:[x,y,0],floor,paid:false})
const connection=(kind,from,to)=>({kind,from,to,directionKnown:true,points:[from.point,to.point]})
const stairs=connection('stairs',end(0),end(10,'B1',-5))
function trip(policy,d=4,to=4,walking=true,gap=false){
  const lift=connection('elevator',end(d),end(to,'B1',-5))
  const cfg={links:[stairs,lift],support:s=>({point:s.point,grounded:true,roundTrip:true}),
    open:s=>({point:s.point,walk:(_,q)=>q,paid:()=>s.paid})}
  const model=new Landing(cfg,{policy})
  const at={...stairs.from,usable:true}
  for(let i=1;i<=32;i++){
    const f=Math.max(0,Math.min(20,i-6)),march=i>6&&i<=26
    const seconds=i/2,ms=i*500,d=f>=6&&march?-1:0
    const e={updated:true,baseSeconds:1.5,seconds,pressureReady:true,heightM:-f/4,pressureSeconds:seconds,
      direction:d,walking:walking===true||walking==='late'&&f>=17,liftDirection:d,
      liftEvents:d?[{direction:d,decisionTime:seconds,deliveredMs:ms}]:[]}
    if(gap&&i===16)e.baseSeconds=8
    const q=model.step(at,{ms,motion:march?'moving':'stopped',delta:[march?.5:0,0]},e)
    if(q.state==='arrived')return q
  }
  return null
}

test('a repeated lift alarm still vetoes a stair without sustained walking',()=>{
  assert.equal(trip('baseline'),null)
  assert.equal(trip('bothEnds',4,4,false),null)
  assert.equal(trip('bothEnds',4,4,'late'),null)
  assert.equal(trip('bothEnds',4,4,true,true),null)
})
test('no override near a shared door or overlapping origin',()=>{
  assert.equal(trip('bothEnds',2,2),null)
  assert.equal(trip('bothEnds',4,8),null)
  assert.equal(trip('distant'),null)
  assert.equal(trip('distant',8,8).link.kind,'stairs')
})
test('two separated doors and sustained progress resolve a conflict',()=>{
  const result=trip('bothEnds')
  assert.equal(result.resolvedConflict,true)
  assert.equal(result.link.kind,'stairs')
})
test('invalid input, interrupted windows and clock semantics',()=>{
  const spec={version:1,intercept:10,weights:Array(12).fill(0)}
  assert.throws(()=>new Locomotion({...spec,version:0}))
  assert.equal(features([null]),null)
  const model=new Locomotion(spec),sample=[9,1,9,1]
  for(let k=1;k<=20;k++){
    model.bin(sample)
    assert.equal(model.active,k===20)
  }
  model.bin(null)
  assert(!model.active)
  assert.throws(()=>model.update({seconds:1,accel:[[2,0,0,0]]}),/Future/)
})
test('time-limited target behind a wall cannot spend backlog when stationary',()=>{
  const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
  let calls=0
  const unit={id:'example',floor:'G',paid:false,accepts:v=>v===0,point:[0,0,0],
    move(){calls++;return false}}
  const display=stationaryDisplay(weights,unit,500)
  for(let i=0;i<10;i++){
    const ms=(i+1)*500,moving=i<6
    const row=display.step({station:'example',ms,sensorMs:ms,base:[moving?i+1:0,0,0],
      delta:[+moving,0],reference:0,grid:i%2?null:{tick:i,candidates:[]}})
    assert.deepEqual(row.point,[0,0,0])
  }
  assert.equal(calls,6)
  assert.equal(display.index,10)
})
