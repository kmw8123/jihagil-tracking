import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {configs,trajectory,replay} from '../sample_recovery/journey.mjs'
import {ConnectedWalk} from './live.mjs'
import {resolve} from 'node:path'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {pathToFileURL,fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const path=f=>fileURLToPath(new URL(f,import.meta.url))
const fingerprint=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const stamp=f=>fingerprint(path(f))
const basis=json(path('../sample_recovery/journey.json'))
const report={source:{},stations:{}}
for(const f of ['../sample_recovery/journey.json','PLAN.md','live.mjs','run.mjs'])report.source[f]=stamp(f)
for(const [f,v] of Object.entries(basis.source))assert.equal(stamp('../sample_recovery/'+f),v)
const sourceDir='artifacts/line1/dec25'
const app=await source(process.argv[2])
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
try{
 const files=json(path('../sample_recovery/edges.json'))
 assert.equal(version(app),files.engine)
 const original=await app.load('domain/physicalWalk')
 for(const [id,folder,digest,script,engine] of configs){
   const st=app.locations.find(s=>s.id===id)
   const before=layers(app,st)
   const baseline=basis.stations[id]
   assert.equal(before.digest,baseline.original)
   const dir=app.path(sourceDir)
   const enginePath=script&&resolve(dir,script)
   if(script)assert.equal(fingerprint(enginePath),engine)
   const mod=script?await import(pathToFileURL(enginePath)):original
   const staged={...app,StationSurface:mod.StationSurface,stationFloorLabel:mod.stationFloorLabel,
    path:(p,...rest)=>p==='public/line1-physical'?resolve(dir,folder,...rest):
      script&&p==='src/domain/physicalWalk.ts'?enginePath:app.path(p,...rest)}
   const after=layers(staged,st)
   assert.equal(version(staged),engine);assert.equal(after.digest,digest)
   if(id==='st-1005'){
     const p=resolve(dir,'daebang-clearance/center.ts')
     report.center=fingerprint(p)
     const {preferDaebangAxis}=await import(pathToFileURL(p))
     const m=after.map,field=m.field
     m.field=function(goal,open=false,lo=-Infinity,hi=Infinity,stepFree=false,inspect=false){
       const next=field.call(this,goal,open,lo,hi,stepFree,inspect)
       if(!open&&!stepFree&&!inspect&&goal>=0&&lo===-Infinity&&hi===Infinity&&this.floor(goal)==='B3')
         preferDaebangAxis(this,goal,next)
       return next
     }
   }
   const envs=[{app,map:before.map,Nav:original.StationNavigator},{app:staged,map:after.map,Nav:mod.StationNavigator}]
   const routes=(await app.loadWalkRoutes(id)).filter(r=>r.boarding?.mode==='normal')
   const totals=report.stations[id]={menus:routes.length,changed:0,cases:{}}
   for(const route of routes){
     const ts=envs.map(e=>trajectory(e,route))
     assert.equal(ts[0].n,ts[1].n)
     const changed=ts[0].hash!==ts[1].hash
     if(changed)totals.changed++
     const seed=parseInt(hash(route.id+'-walk-1225').slice(0,8),16)
     for(const noise of [0,.36,.72])for(const lead of [0,4]){
       const stats=totals.cases[noise+'-'+lead]??={baseline:{},live:{},stage:{},lost:0,won:0,stageLost:0,stageWon:0}
       const results=[]
       for(let n=0;n<3;n++){
         const i=Number(n===2)
         let run=0,max=0
         const diag={missing:0,blocked:0,level_pending:0,unresolved:0,stalls:0,stalledEnd:0}
         const result=replay(envs[i],ts[i],seed,noise,lead,n?ConnectedWalk:undefined,
           (j,r,s,target)=>{
             if(r.status==='mapped'){run=0;return}
             assert(Object.hasOwn(diag,r.status))
             diag[r.status]++;run++
             if(run===10)diag.stalls++
             max=Math.max(max,run)
           })
         diag.stalledEnd=Number(run>=10)
         const key=['baseline','live','stage'][n]
         sum(stats[key],result);sum(stats[key],diag)
         stats[key].max=Math.max(stats[key].max??0,max)
         results.push(result)
       }
       const [a,b,c]=results
       if(a.end&&!b.end)stats.lost++
       if(!a.end&&b.end)stats.won++
       if(b.end&&!c.end)stats.stageLost++
       if(!b.end&&c.end)stats.stageWon++
     }
   }
   assert.equal(totals.changed,baseline.changed)
   for(const [k,c] of Object.entries(totals.cases)){
     for(const [name,value] of Object.entries(baseline.cases[k].old))assert.equal(c.baseline[name],value)
     console.log(id,k,c.baseline.ticks,...[c.baseline,c.live,c.stage].map(v=>[v.joint5,v.end,v.wrong,v.zone,v.stalledEnd]),c.lost,c.stageLost)
   }
 }
 const f=path('report.json')
 if(!existsSync(f)&&process.argv.includes('--write'))writeFileSync(f,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(f))
}finally{await app.close()}
