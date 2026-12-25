// Keep failing approaches local. Only error counts and test conditions are shared.
import {replay,trajectory} from '../sample_recovery/journey.mjs'
import {ConnectedWalk} from '../continuity/live.mjs'
import {source,json,hash,layers} from '../station_system/source.mjs'
import {label,version} from '../floor_sync/windows.mjs'
import {gap} from '../station_system/tracking.mjs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import {writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const basis=json(file('../continuity/cross.json')).stations
const edges=json(file('../sample_recovery/edges.json'))
const app=await source(process.argv[2])
try{
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 const rank=r=>hash('cross-1225/'+r.id)
 assert.equal(version(app),edges.engine)
 const tests={}
 for(const st of app.locations.filter(s=>basis[s.id])){
   const {before:a,after:b}=basis[st.id]
   if(b.joint5>=a.joint5&&b.end===1&&b.joint5>=.95*b.ticks)continue
   const {map,digest}=layers(app,st)
   assert.equal(digest,edges.rows.find(k=>k.id===st.id).digest)
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const route=routes.sort((x,y)=>rank(x)<rank(y)?-1:rank(x)>rank(y)?1:0)[0]
   const env={app,map,Nav},t=trajectory(env,route)
   const seed=parseInt(hash(route.id+'-transfer-2512').slice(0,8),16)
   let active
   class Watch extends ConnectedWalk{
    constructor(...args){super(...args);active=this}
   }
   const log=[]
   const r=replay(env,t,seed,.36,0,Watch,(j,v,s,q)=>{
     const i=active.cell
     const around=[0,1,2,3].map(k=>map.links[4*i+k]).filter(k=>k>=0)
     log.push({j,k:q.i,i,p:q.p,u:map.xyz(i),truth:q.f,f:label(app,map,i),floorNext:[...new Set(around.map(k=>label(app,map,k)))],
       xy:active.xy.slice(),res:Math.round(gap(q.p,s.point)*100),out:v.status,bank:s.bank,refBank:q.bank,
       manual:!!map.manualRun?.[i],targetManual:!!map.manualRun?.[q.i]})
   })
   for(const [k,v] of Object.entries(r))assert.equal(v,b[k])
   const far=log.findIndex(row=>row.res>=200)
   let start=far
   if(start<0)start=log.findIndex(row=>row.out!=='mapped')
   if(start<0)start=log.length-1
   const t0=log[start],first=log.findIndex((row,i)=>i<=start&&row.i===t0.i)
   const lines=log.slice(Math.max(0,first-3),start+4)
   const difference=lines.filter(row=>row.f!==row.truth)
   const dx=lines[0].p[0]-t0.p[0],dz=lines[0].p[2]-t0.p[2]
   console.log(st.label,st.id,b.joint5+'/'+b.ticks,t0.out,t0.res,first,start,'floors',t0.f,t0.truth,'mixed',difference.length,'err',Math.round((t0.p[0]-t0.u[0])*10),Math.round((t0.p[2]-t0.u[2])*10),'entry',Math.round(dx*10),Math.round(dz*10),'pay',t0.refBank,t0.bank)
   tests[st.id]={route:route.id,first,start,lines,log}
 }
 const f=app.path('artifacts/line1/dec25/rolling-01/outliers.log')
 if(!existsSync(f))writeFileSync(f,JSON.stringify(tests),{flag:'wx'})
 else assert.deepEqual(json(f),tests)
}finally{await app.close()}
