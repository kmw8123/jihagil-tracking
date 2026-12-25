import test from 'node:test'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {cellSurface,MapDisplay} from '../station_system/tracking.mjs'
import {json} from '../station_system/source.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {FloorSync,connected} from './adapter.mjs'
const model=new TimeModel(json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url))))
const app={stationFloorLabel:(_,level)=>level}

function scene({wall=false,gate=false,reverse=false,far=false,jump=false}={}){
  const floor=i=>i>=(far?85:20)?'B2':'B1'
  const at=x=>Math.round(x*10)
  const xyz=i=>[i/10,jump&&i>=20?.40:0,0]
  return {pitch:.10,nearest:p=>at(p[0]),data:{count:101,gates:[{}],station:'fixture'},
    blockers:new Set(),xyz,floor,
    walk(w,dx,dz,length){
      if(!length||reverse&&dx>0)return w
      const x=Math.max(0,Math.min(wall?1.8:10,w.point[0]+dx*length/Math.hypot(dx,dz)))
      const i=at(x)
      return {...w,i,paid:gate&&x>=1.8?0:w.paid,point:[x,xyz(i)[1],0]}
    }}
}
function run(g,Type=FloorSync,session=null){
  const cursor=cellSurface(app,g,0)
  const tracker=Type===FloorSync?new Type(model,cursor,0,app,g,session):new Type(model,cursor,0)
  let last=0
  const send=(x,level,age=0,reference=level)=>{
    const tick=tracker.index,ms=500*tick,delta=[x-last,0]
    last=x
    return tracker.step({station:cursor.id,ms,sensorMs:age===null?null:ms-age,
      base:[x,0,level],reference,delta,grid:tick%2?null:{tick,candidates:[]}})
  }
  send(0,-1);send(.5,-1);send(1,-1)
  return {cursor,send}
}
test('on-time sensor previously froze precisely at the stair boundary',()=>{
  const a=run(scene(),MapDisplay),b=run(scene())
  for(const t of [a,b]){
    assert.equal(t.send(1.5,-1).status,'mapped')
    assert.equal(t.send(2,-2).status,'level_pending')
    assert.equal(t.send(2.5,-2).status,'level_pending')
  }
  assert.equal(a.send(3,-2).status,'level_pending')
  assert.equal(b.send(3,-2).status,'mapped')
  assert.equal(a.cursor.floor,'B1')
  assert.equal(b.cursor.floor,'B2')
})
test('never opens a wall, a fare gate, one-way edge, height discontinuity or a distant transition',()=>{
  for(const k of ['wall','gate','reverse','jump','far']){
    const g=scene({[k]:true}),{cursor:s,send}=run(g)
    const before=s.point
    assert.equal(connected(app,g,s,-2,1.1,0),false,k)
    for(const x of [1.5,2,2.5])assert.equal(send(x,-2).status,'level_pending')
    assert.deepEqual(s.point,before)
    assert(!s.paid)
  }
})
test('stale and missing samples, one-off impossible floor and interrupted sequence cannot authorize moves',()=>{
  const {send,cursor}=run(scene())
  assert.equal(send(1.5,99).status,'level_pending')
  assert.equal(send(2,-2,null).status,'missing')
  assert.equal(send(2.2,-2,700).status,'missing')
  assert.equal(send(2.5,-2).status,'level_pending')
  assert.equal(send(2.8,-2,0,-1).status,'level_pending')
  assert.equal(send(3,-2).status,'level_pending')
  assert.equal(cursor.point[0],1)
})
test('a linked elevator session stays under its own controls',()=>{
  const {cursor,send}=run(scene(),FloorSync,{advance:()=>null})
  for(const x of [1.5,2,2.5,3])assert.equal(send(x,-2).status,'level_pending')
  assert.equal(cursor.point[0],1)
})
