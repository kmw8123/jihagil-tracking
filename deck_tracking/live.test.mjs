import test from 'node:test'
import assert from 'node:assert/strict'
import {json} from '../station_system/source.mjs'
import {cellSurface} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {detour,ReturnWalk,HeadingWalk} from './live.mjs'
import {fileURLToPath} from 'node:url'
const app={stationFloorLabel:(_,f)=>f}
const model=new TimeModel(json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url))))
// Lower walkway ends under the upper deck. Both share one junction at i=14.
function fixture(){
 const cells=new Int16Array(4*31)
 for(let i=0;i<31;i++)cells.set([Math.abs(i-14),+(i>14),Math.max(0,i-14)*150,0],4*i)
 for(let i=15;i<31;i++)cells[4*i]--
 const map={data:{count:31,gates:[{}],station:'grid'},cells,pitch:.15,blockers:new Set(),
  nearest:()=>0,xyz:i=>[cells[4*i]*.15,cells[4*i+2]/1000,cells[4*i+1]*.15],
  floor:i=>i<21?'B1':'1F',step(i,x,z){
   for(const j of [i+1,i-1])if(j>=0&&j<31&&cells[4*j]-cells[4*i]===x&&cells[4*j+1]-cells[4*i+1]===z)
    return this.ban===j?-1:j
   return -1
  },
  walk(w,x,z,l){
   assert(Math.abs(l-.15)<1e-6)
   const i=this.step(w.i,Math.round(x/.15),Math.round(z/.15))
   assert(i>=0&&!this.blockers.has(i))
   return {...w,i,paid:i>=24?0:-1,point:this.xyz(i)}
  }}
 return map
}
function init(Type){
 const m=fixture(),s=cellSurface(app,m,0),t=new Type(model,s,0,app,m)
 const emit=(f,a,b,age=0)=>{
   const n=t.index,ms=n*500
   return t.step({station:s.id,ms,sensorMs:age===null?null:ms-age,
    reference:f,delta:[a,b],base:[2.1,.15,f],grid:n%2?null:{tick:n,candidates:[]}})
 }
 emit(-1,0,0)
 return {m,s,t,emit}
}
test('retracing a branch requires 29 directed steps even if the new level is just 15 cm away on plan',()=>{
 const m=fixture(),search=()=>detour(app,m,0,[2.1,.15],1)
 const path=search()
 assert(path.length>=28)
 path.forEach((i,k)=>assert.equal(i,k+1))
 m.ban=6
 assert.deepEqual(search(),[])
 delete m.ban
 m.blockers.add(15)
 assert.deepEqual(search(),[])
 m.blockers.clear()
 m.manualRun=new Uint8Array(31);m.manualRun[5]=1
 assert.deepEqual(search(),[])
 m.manualRun[5]=0
 m.cells[4*18+2]=1200
 assert.deepEqual(search(),[])
})
for(const Type of [ReturnWalk,HeadingWalk]){
 test(Type.name+' cannot switch decks at a stop or after a single conflict',()=>{
  const {t,emit,s}=init(Type)
  emit(1,.15,0)
  assert(t.cell<10)
  assert.equal(t.repairs,0)
  const start=s.point
  for(let k=0;k<7;k++)assert.equal(emit(1,0,0).status,'level_pending')
  assert.deepEqual(s.point,start)
  assert.equal(s.bank,-1)
  assert.equal(emit(1,.6,0,500).status,'missing')
  assert.equal(emit(1,.6,0,750).status,'missing')
  assert.equal(emit(1,.6,0,null).status,'missing')
  assert.deepEqual(s.point,start)
 })
 test(Type.name+' pays by walking the gate and clears a stale plan after a gap',()=>{
  const {t,emit,s}=init(Type)
  emit(1,-.45,0);emit(1,.45,0)
  assert(t.repairs&&t.trail.length)
  const old=t.cell
  emit(1,.45,0,null)
  assert.equal(t.trail.length,0)
  assert.equal(t.cell,old)
  for(let j=0;j<10;j++){
   const last=t.cell
   emit(1,j%2?.45:-.45,0)
   assert(Math.abs(t.cell-last)<=5)
   assert.equal(s.bank,t.cell<24?-1:0)
  }
  assert(s.accepts(1)&&s.paid)
 })
}
