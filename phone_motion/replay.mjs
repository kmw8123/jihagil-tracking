import {DeviceWalk} from './live.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {source,json,hash} from '../station_system/source.mjs'
import {extended,primary} from '../station_system/inventory.mjs'
import {gangnam} from '../station_system/gangnam.mjs'
import {cellSurface,interchangeSurface,gap} from '../station_system/tracking.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'

const path=k=>fileURLToPath(new URL(k,import.meta.url))
const stamp=f=>hash(readFileSync(f,'utf8').replaceAll('\r\n','\n'))
const prior=json(path('../imu_bridge/stations.json'))
const portable=json(path('../pace_transfer/portable.json'))
const bytes=readFileSync(process.argv[3])
assert.equal(hash(bytes),portable.digest)
const weights=new TimeModel(json(path('../temporal_vote/time.json')))
const pace=decode(bytes)
const windows=[]
for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
 const src=JSON.parse(line)
 const records=src.map(([t_ns,channel,values])=>({channel,values,t_ns,recv_ns:t_ns}))
 const delayed=records.filter(e=>e.t_ns<=3e9||e.t_ns>5e9).map(e=>({...e,
     recv_ns:e.t_ns+({acc:7,gyro:5,baro:7,rotation:6})[e.channel]*1e6}))
 delayed.sort((a,b)=>a.recv_ns-b.recv_ns)
 windows.push([records,delayed])
}
assert.equal(windows.length,42)
const report={source:{},stations:{},total:{},weights:portable.digest,fieldVerified:false}
for(const f of ['PLAN.md','live.mjs','replay.mjs','replay.py','../phone_ticks/live.mjs',
  '../imu_bridge/stations.json','../pace_transfer/portable.json','../imu_bridge/live.mjs'])
  report.source[f]=stamp(path(f))
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25')
const build=app.path('artifacts/line1/dec26/pc-gates')
const fixture=json(resolve(build,'verified.json'))
const previous=json(resolve(dir,'pc-gates/manifest.json'))
const stampEngine=resolve(dir,'pc-check/final.ts')
const {StationSurface,stationFloorLabel}=await import(pathToFileURL(stampEngine))
assert.equal(stamp(stampEngine),prior.engine)
assert.equal(fixture.engine,prior.engine)
report.engine=fixture.engine
let count=0
function trial(unit,env,map,events,mode,index,stats){
 const station=unit.id
 const start=unit.point.slice()
 const device=new DeviceWalk({station,session:{app:env,map,weights,unit,pace,heading:(index%4)*Math.PI/2},delayNs:1e7})
 let emitted=0,max=0,prefix=[],regained=false
 function accept(out){
   for(const r of out){
     assert.equal(r.ms,500*++emitted)
     assert.equal(r.receivedNs,r.ms*1e6+1e7)
     assert.equal(r.fieldVerified,false)
     stats[mode+'Frames']++
     if(r.ms<=3000)prefix.push([r.status,r.step,r.motion])
     if(mode==='delayed'&&r.ms>3000&&r.ms<=5000){
       assert.equal(r.status,'missing')
       assert.equal(r.step,0)
       stats.gaps++
     }else{
       if(r.status==='missing')stats.loss++
       if(r.ms>5000&&r.motion==='moving')regained=true
     }
     max=Math.max(max,gap(start,unit.point))
     const k=mode+'_'+r.status
     stats[k]=(stats[k]??0)+1
   }
 }
 for(const e of events){e.station=station;accept(device.push(e))}
 accept(device.flush(8010000000))
 assert.equal(emitted,16)
 assert.equal(device.phone.counts.late,0)
 if(max>.1)stats[mode+'Moving']++
 if(regained)stats[mode+'Signal']++
 device.close()
 return prefix
}
try{
 for(const [i,st] of app.locations.entries()){
   const overlay=previous.stages[st.id]
   const env={...app,StationSurface,stationFloorLabel,
     path:(p,...a)=>overlay&&p==='public/line1-physical'?resolve(dir,overlay[0],...a):app.path(p,...a)}
   const w=st.key.startsWith('l1-')?await extended(env,st):primary(env,st)
   assert.equal(w.row.digest,prior.stations[st.id].digest)
   let digest=w.row.digest
   if(st.id==='st-0158'){
     const spec=readFileSync(app.path('artifacts/line1/dec26/access/gate-only/walk.json'))
     const data=readFileSync(app.path('public/line1-physical/st-0158/surface.bin'))
     const scene=readFileSync(app.path('public/line1-physical/st-0158/scene.bin'))
     const sig=fixture.requests[st.id]
     assert.deepEqual([hash(spec),hash(scene),hash(data)],[sig['walk.json'],sig['scene.bin'],sig['surface.bin']])
     digest=hash([hash(spec),hash(scene),hash(data)].join('/'))
     const doc=JSON.parse(spec)
     assert.deepEqual(doc.routes,w.map.data.routes)
     w.map=new StationSurface(doc,data.buffer.slice(data.byteOffset,data.byteOffset+data.length))
   }
   const stats={origins:0,cleanFrames:0,delayedFrames:0,cleanMoving:0,delayedMoving:0,
        cleanSignal:0,delayedSignal:0,gaps:0,loss:0}
   function visit(create){
     const pair=windows[count%windows.length]
     const a=trial(create(),env,w.map,pair[0],'clean',count,stats)
     const b=trial(create(),env,w.map,pair[1],'delayed',count,stats)
     assert.deepEqual(a,b)
     count++;stats.origins++
   }
   if(w.map){
     for(const k of new Set(w.agents))visit(()=>cellSurface(env,w.map,k))
   }else{
     const g=w.engine?null:await gangnam(env,w.gates)
     try{
       for(const node of w.doc.nodes.filter(e=>e.kind==='exit'))
         visit(()=>g?g.begin(node.position,node.level):interchangeSurface(st.id,w.engine,node))
     }finally{g?.dispose()}
   }
   assert.equal(stats.origins,prior.stations[st.id].origins)
   report.stations[st.id]={digest,...stats}
   for(const [k,v] of Object.entries(stats))report.total[k]=(report.total[k]??0)+v
   if(i%25===24)console.log('checked',i+1,count)
 }
 assert.equal(count,632)
 assert.equal(Object.keys(report.stations).length,105)
 console.log(report.total)
 const dest=path('report.json')
 if(existsSync(dest))assert.deepEqual(report,json(dest))
 else writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}finally{await app.close()}
