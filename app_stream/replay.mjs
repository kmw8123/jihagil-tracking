// Exercise the app's CURRENT assets, not an earlier geometry research overlay.
import {Bridge,planarUnit} from './receiver.mjs'
import {DeviceWalk} from '../phone_motion/live.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {source,json,hash} from '../station_system/source.mjs'
import {extended,primary} from '../station_system/inventory.mjs'
import {gangnam} from '../station_system/gangnam.mjs'
import {cellSurface,levelCode,gap} from '../station_system/tracking.mjs'
import {readFileSync,writeFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const path=k=>fileURLToPath(new URL(k,import.meta.url))
const raw=readFileSync(process.argv[3])
assert.equal(hash(raw),json(path('../pace_transfer/portable.json')).digest)
const pace=decode(raw),weights=new TimeModel(json(path('../temporal_vote/time.json')))
const windows=[]
for await (const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
 const input=JSON.parse(line)
 windows.push([false,true].map(delayed=>{
   const rows=input.filter(([t])=>!delayed||t<=3e9||t>5e9).map(([t,c,v])=>
     [t,t+(delayed?{acc:7,gyro:5,rotation:6,baro:7}[c]*1e6:0),c,v])
      .sort((a,b)=>a[1]-b[1])
   const batches=[]
   let i=0
   for(let untilNs=1e8;untilNs<=81e8;untilNs+=1e8){
     const start=i
     while(i<rows.length&&rows[i][1]<=untilNs)i++
     batches.push({kind:'batch',token:1,untilNs,rows:rows.slice(start,i)})
   }
   assert.equal(i,rows.length)
   return {rows,batches}
 }))
}
assert.equal(windows.length,42)
const app=await source(process.argv[2])
const {interchangeSurface}=await app.load('services/gpsSurfaces')
const report={source:{},stationCount:0,mobileCount:0,lineCount:0,origins:0,unsupported:0,
   total:{},mobile:{},fieldVerified:false,realDevice:false,simulatedTransport:true,appMaps:true}
for(const f of ['receiver.mjs','PLAN.md','replay.py','replay.mjs','../phone_motion/live.mjs',
 '../station_system/tracking.mjs','../imu_bridge/live.mjs','../phone_ticks/live.mjs'])
 report.source[f]=hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
for(const f of ['domain/physicalWalk','services/gpsSurfaces','domain/interchange'])
 report.source[f]=hash(readFileSync(app.path('src',f+'.ts'),'utf8').replaceAll('\r\n','\n'))
const digests=[]
function trial(st,w,create,mobile){
 const index=report.origins++
 const station=st.id
 const heading=(index%4)*Math.PI/2
 const session=()=>({unit:create(),app,map:w.map,weights,pace,heading})
 let prefix
 for(const [n,{rows,batches}] of windows[index%windows.length].entries()){
   const mode=n?'gap':'clean'
   const add=(key,v=1)=>{
      for(const table of mobile?[report.mobile,report.total]:[report.total])
        table[mode+'_'+key]=(table[mode+'_'+key]??0)+v
   }
   const job=session()
   if(!job.unit){report.unsupported++;return}
   const origin=job.unit.point.slice()
   const device=new DeviceWalk({station,session:job,delayNs:10e6})
   const expected=[]
   for(const [t_ns,recv_ns,channel,values] of rows)
     expected.push(...device.push({station,channel,t_ns,recv_ns,values}))
   expected.push(...device.flush(81e8))
   device.close()
   const actual=new Bridge({token:1,station,create:session})
   actual.accept({kind:'start',token:1,baro:true})
   const frames=batches.flatMap(b=>actual.accept(b))
   assert.equal(actual.late,0)
   actual.accept({kind:'stop',token:1})
   assert(actual.closed)
   assert.equal(frames.length,16)
   assert.deepEqual(frames,expected)
   if(!n)prefix=frames.slice(0,6)
   else assert.deepEqual(frames.slice(0,6),prefix)
   let recovery=false,far=0
   for(const [j,r] of frames.entries()){
      assert.equal(r.ms,(j+1)*500)
      assert.equal(r.fieldVerified,false)
      assert.equal(r.receivedNs,r.ms*1e6+1e7)
      add('frames')
      add(r.status)
      if(r.point)far=Math.max(far,gap(origin,r.point))
      if(n&&r.ms>3000&&r.ms<=5000){
        assert.equal(r.status,'missing')
        assert.equal(r.step,0)
        add('expectedGap')
      }
      if(n&&r.ms>5000&&r.motion==='moving')recovery=true
   }
   add('origins')
   add('matchedFrames',frames.length)
   add('moving',Number(far>.1))
   if(n)add('signalRestored',Number(recovery))
 }
}
try{
 for(const st of app.locations){
   const line=st.key.startsWith('l1-')
   const w=line?await extended(app,st):primary(app,st)
   digests.push(w.row.digest)
   const mobile=app.mobile.some(m=>m.id===st.id)
   const visit=create=>trial(st,w,create,mobile)
   if(line){
     report.lineCount++
     for(const k of new Set(w.agents))visit(()=>cellSurface(app,w.map,k))
   }else{
     const g=w.engine?null:await gangnam(app,w.gates)
     try{
       for(const node of w.doc.nodes.filter(x=>x.kind==='exit')){
         if(g)visit(()=>g.begin(node.position,node.level))
         else visit(()=>{
           const start=w.engine.pose(node),env=interchangeSurface(w.engine,start)
           return planarUnit(st.id,start.p,{name:start.floor,code:levelCode(start.floor)},
              {walk:env.surface.walk,paid:()=>env.state.paid})
         })
       }
     }finally{g?.dispose()}
   }
   report.stationCount++
   if(mobile)report.mobileCount++
   if(report.stationCount%20===0)console.log('Maps',report.stationCount,report.origins)
 }
 report.maps=hash(digests.join('/'))
 assert.equal(report.stationCount,app.locations.length)
 assert.equal(report.mobileCount,app.mobile.length)
 assert.equal(report.total.clean_origins+report.unsupported,report.origins)
 console.log(report.total,report.mobile,report.unsupported)
 writeFileSync(path('report.json'),JSON.stringify(report,null,2)+'\n')
}finally{await app.close()}
