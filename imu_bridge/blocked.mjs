import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {fileURLToPath,pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {source,json,hash} from '../station_system/source.mjs'
import {extended} from '../station_system/inventory.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {WalkSession} from './live.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {routeChecks} from '../blocked_motion/routes.mjs'

const path=k=>fileURLToPath(new URL(k,import.meta.url))
const stamp=f=>hash(readFileSync(f,'utf8').replaceAll('\r\n','\n'))
const windows=[]
for await(const s of createInterface({input:process.stdin,crlfDelay:Infinity}))windows.push(JSON.parse(s))
const prior=json(path('stations.json')),bytes=readFileSync(process.argv[3])
assert.equal(prior.speed,hash(bytes))
for(const [name,key] of Object.entries(prior.source))assert.equal(stamp(path(name)),key)
assert.equal(prior.inputWindows,windows.length)
const pace=decode(bytes),weights=new TimeModel(json(path('../temporal_vote/time.json')))
const app=await source(process.argv[2])
const report={source:{},stations:{},cases:0,menus:0,arrived:0,fieldVerified:false}
for(const f of ['stations.json','blocked.mjs','blocked.py','../blocked_motion/routes.mjs'])
 report.source[f]=stamp(path(f))
try{
 const engine=app.path('artifacts/line1/dec25/pc-check/final.ts')
 assert.equal(stamp(engine),prior.engine)
 const {StationSurface,stationFloorLabel,StationNavigator}=await import(pathToFileURL(engine))
 const env={...app,StationSurface,stationFloorLabel}
 let order=0
 for(const st of app.locations){
   const prev=prior.stations[st.id]
   if(prev.moving===prev.trials){order+=prev.origins;continue}
   const {row,map,agents}=await extended(env,st)
   assert.equal(row.digest,prev.digest)
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding)
   let missing=0
   const cases=[]
   for(const i of new Set(agents)){
     const steps=windows[order++%windows.length]
     const tests={}
     for(const [k,[name,x,z]] of [['+X',1,0],['+Z',0,1],['-X',-1,0],['-Z',0,-1]].entries()){
       const unit=cellSurface(env,map,i),origin=unit.point.slice()
       const w=new WalkSession({pace,weights,app:env,map,unit,heading:k*Math.PI/2})
       const counts={}
       let max=0
       for(const data of steps){
         const p=w.step({...data,station:st.id})
         if(!p)continue
         max=Math.max(max,gap(origin,unit.point))
         counts[p.status]=(counts[p.status]??0)+1
       }
       const next=map.step(i,x,z)
       const direct=cellSurface(env,map,i)
       for(let j=0;j<10;j++)direct.move(.05*x,.05*z)
       tests[name]={failed:max<=.1,adjacent:next>=0&&!map.blockers.has(next),
           directMm:Math.round(1000*gap(origin,direct.point)),maxMm:Math.round(max*1000),counts}
     }
     const failed=Object.entries(tests).filter(([_,v])=>v.failed).map(([name])=>name)
     if(!failed.length)continue
     const checks=routeChecks(env,map,StationNavigator,routes,i)
     const labels=[...new Set(routes.filter(r=>map.data.routes[r.id]?.start&&map.nearest(map.data.routes[r.id].start)===i)
          .map(r=>r.boarding.startLabel??r.boarding.exit))]
     cases.push({labels,failed,tests,checks})
     missing+=failed.length
     report.cases+=failed.length;report.menus+=checks.menus;report.arrived+=checks.arrived
     console.log(st.label,labels,failed.map(k=>[k,tests[k].adjacent,tests[k].directMm]),checks)
   }
   assert.equal(missing,prev.trials-prev.moving)
   report.stations[st.id]=cases
 }
 assert.equal(order,prior.total.origins)
 assert.equal(report.cases,prior.total.trials-prior.total.moving)
 const target=path('blocked.json')
 if(existsSync(target))assert.deepEqual(report,json(target))
 else writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}finally{await app.close()}
