import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {source,json,hash} from '../station_system/source.mjs'
import {primary} from '../station_system/inventory.mjs'
import {interchangeSurface,gap} from '../station_system/tracking.mjs'
import {gangnam} from '../station_system/gangnam.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {MotionInput} from './session.mjs'
import {ParticleTracker} from './particles.mjs'
import {shortSurface} from './base-adapter.mjs'

const path=p=>fileURLToPath(new URL(p,import.meta.url))
const fingerprints=json(path('freeze.json')),prior=json(path('../phone_motion/report.json'))
const bytes=readFileSync(process.argv[3])
assert.equal(hash(bytes),fingerprints.model)
assert.equal(prior.weights,fingerprints.model)
const model=decode(bytes)
const app=await source(process.argv[2])
const frames=JSON.parse(readFileSync(0,'utf8'))
const report={trainingReplay:true,synthetic:true,fieldVerified:false,stationTracks:0,
   seed:20261226,model:fingerprints.model,files:{},app:{},stations:{}}
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
for(const f of ['BASE.md','base-adapter.mjs','base.mjs','base.py','particles.mjs','session.mjs',
 '../station_system/source.mjs','../station_system/gangnam.mjs','../station_system/tracking.mjs',
 '../station_system/inventory.mjs','../imu_bridge/replay.py','../phone_motion/report.json']){
 report.files[f]=stamp(path(f))
 if(fingerprints.inputs[f])assert.equal(report.files[f],fingerprints.inputs[f])
}
for(const f of ['src/domain/interchange.ts','src/domain/stationFareZones.ts','src/services/positionLabMovement.ts'])
  report.app[f]=stamp(app.path(f))
report.app.mesh=hash(readFileSync(app.path('public/models/gangnam-navmesh.bin')))
let index=0
function replay(make,stats){
 const control=make(),origin=[...control.point]
 const adapter=shortSurface(make),pf=new ParticleTracker(adapter)
 const m=new MotionInput(model,index%4*Math.PI/2)
 let far=0,rawFar=0
 const window=frames[index++]
 assert.equal(window.length,32)
 for(const tick of window){
   const {ms,dx,dz}=m.step(tick)
   const before=pf.current,prev=[...control.point],d=Math.hypot(dx,dz)
   if(dx!=null&&dz!=null&&d>0)control.move(dx,dz)
   const s=pf.push(ms,dx,dz)
   stats.frames++
   if(!s.available){stats.missing++;continue}
   assert(d<=.750001)
   const actual=gap(before.point,s.point),raw=gap(prev,control.point)
   assert(actual<=.75001&&raw<=.75001)
   assert(s.level===before.level)
   if(d===0){assert(actual===0&&raw===0);stats.stopped++}
   if(d>=.03){
     stats.commanded++
     stats.rawBlocked+=Number(raw<=.001)
     stats.blocked+=Number(actual<=.001)
   }
   if(s.paid!==before.paid)stats.gateChanges++
   far=Math.max(far,gap(s.point,origin));rawFar=Math.max(rawFar,gap(control.point,origin))
 }
 stats.rawMoving+=Number(rawFar>.1);stats.moving+=Number(far>.1)
 stats.clones+=adapter.clones;stats.origins++
}
try{
 assert.equal(frames.length,40)
 const base=app.locations.filter(s=>!s.key.startsWith('l1-'))
 assert.deepEqual(base.map(x=>x.id),['st-0222','st-0205','st-0208'])
 for(const st of base){
   const w=primary(app,st)
   assert.equal(w.row.digest,prior.stations[st.id].digest)
   const g=w.engine?null:await gangnam(app,w.gates)
   const counters=report.stations[st.id]={digest:w.row.digest,origins:0,frames:0,missing:0,
    stopped:0,commanded:0,rawBlocked:0,blocked:0,rawMoving:0,moving:0,gateChanges:0,clones:0}
   try{
     for(const node of w.doc.nodes.filter(n=>n.kind==='exit')){
       replay(()=>g?g.begin(node.position,node.level):interchangeSurface(st.id,w.engine,node),counters)
     }
   }finally{g?.dispose()}
   assert.equal(counters.origins,prior.stations[st.id].origins)
   console.log(st.label,counters)
 }
 assert.equal(index,40)
 if(existsSync(path('base.json')))assert.deepEqual(report,json(path('base.json')))
 else writeFileSync(path('base.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}finally{await app.close()}
