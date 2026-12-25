import test from 'node:test'
import assert from 'node:assert/strict'
import {json} from '../station_system/source.mjs'
import {cellSurface} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {ConnectedWalk,search} from './live.mjs'
import {fileURLToPath} from 'node:url'

const app={stationFloorLabel:(_,f)=>f}
const model=new TimeModel(json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url))))
function make({wall=-1,direction=false}={}){
 const cells=new Int16Array(4*50)
 for(let i=0;i<50;i++)cells.set([Math.min(i,6),Math.max(0,i-6),i>=12?140:0,0],4*i)
 const map={data:{station:'grid',count:50,gates:[{}]},pitch:.15,blockers:new Set(),cells,
  xyz:i=>[cells[4*i]*.15,cells[4*i+2]/1000,cells[4*i+1]*.15],
  nearest:([x,,z])=>Math.round((x+z)/.15),
  floor:i=>i<12?'B1':'B2',
  step(i,x,z){
   if(direction&&x+z<0)return -1
   const j=i+x+z
   if(j>=50||j<0||j===wall||cells[4*j]-cells[4*i]!==x||cells[4*j+1]-cells[4*i+1]!==z)return -1
   return j
  },
  walk(w,dx,dz,l){
   assert(Math.abs(l-.15)<1e-5)
   const i=this.step(w.i,Math.round(dx/.15),Math.round(dz/.15))
   return i<0?w:{...w,i,point:this.xyz(i),paid:i>=8?0:-1}
  }}
 const s=cellSurface(app,map,0),t=new ConnectedWalk(model,s,0,app,map)
 const tick=(i,a,b,age=0,f=i>=12?-2:-1)=>{
   const [x,,z]=map.xyz(i),tick=t.index,ms=tick*500
   return t.step({station:'grid',ms,sensorMs:age===null?null:ms-age,delta:[a,b],base:[x,z,f],
    reference:f,grid:tick%2?null:{tick,candidates:[]}})
 }
 tick(0,0,0)
 return {map,s,t,tick}
}
test('corner motion requires connected fare and stair steps',()=>{
 const {t,s,tick}=make()
 tick(4,.6,0)
 assert.equal(s.bank,-1)
 tick(8,.3,.3)
 assert.equal(s.bank,0)
 assert.equal(t.cell,8)
 assert.equal(tick(12,0,.6).floor,'B2')
 assert.equal(t.cell,12)
})
test('no steps through barriers, reversed one-way links, manual-only sections or excessive rise',()=>{
 const {map}=make({wall:5})
 assert.deepEqual(search(app,map,0,[.9,.6],-1,8),[1,2,3,4])
 const {map:m}=make({direction:true})
 assert.deepEqual(search(app,m,6,[0,0],-1,8),[])
 m.manualRun=new Uint8Array(50);m.manualRun[3]=1
 assert.deepEqual(search(app,m,0,[.9,0],-1,8),[1,2])
 m.cells[4*2+2]=286
 assert.deepEqual(search(app,m,0,[.9,0],-1,8),[1])
})
test('clock gaps, duplicates, missing frames and stops cannot advance',()=>{
 const {s,t,tick}=make()
 tick(4,.6,0)
 const before=s.point
 for(const age of [500,750,null])assert.equal(tick(8,.3,.3,age).status,'missing')
 tick(10,0,0)
 assert.equal(t.cell,4);assert.deepEqual(s.point,before)
 assert.throws(()=>t.step({station:s.id,ms:1,sensorMs:1}))
})
test('missing link and conflicting floor never cause an artificial arrival',()=>{
 const {t,tick,s}=make({wall:7})
 tick(4,.6,0)
 tick(8,.3,.3)
 for(let i=12;i<=20;i+=4)tick(i,0,.6)
 assert.equal(tick(24,0,.6).status,'level_pending')
 assert.equal(t.cell,6);assert.equal(s.bank,-1)
 assert.equal(s.floor,'B1')
})
test('initial walking adapter rejects an elevator session',()=>{
 const {s,map}=make()
 assert.throws(()=>new ConnectedWalk(model,s,0,app,map,{}))
})
