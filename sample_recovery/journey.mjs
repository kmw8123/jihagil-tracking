// A single causal tracking state from the actual menu's entrance to its platform.
// Only the offline evaluator can see the planned route and the correct paid zone.
import {hash,json,layers,source} from '../station_system/source.mjs'
import {gap,cellSurface} from '../station_system/tracking.mjs'
import {label,version} from '../floor_sync/windows.mjs'
import {ConfirmedCrossing} from '../floor_agreement/conservative.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const path=f=>fileURLToPath(new URL(f,import.meta.url))
const model=new TimeModel(json(path('../temporal_vote/time.json')))
const registry=json(path('edges.json'))
export const configs=[
  ['st-0155','dongdaemun-boundary/trial','abdaa2b65cefd61633603ffee5814da07e4e5f1a82c11055497b7139221cfc12',
   'dongdaemun-boundary/candidate.ts','53cd13ea845bb9782bdbdc7147e7c05ddc83fd57205d259a390f09b2edb0e840'],
  ['st-1005','daebang-boundary/blocked','d0b43b61d1906f84c8e5be4d25d38a05c523a3cfa3d32518666d7e360aa50fbf',null,registry.engine]
]
const stamp=f=>hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
const base=json(path('../floor_agreement/check.json'))
const report={source:{},stations:{}}
for(const [name,s] of Object.entries(base.source)){
  const f='../floor_agreement/'+name
  assert.equal(stamp(f),s)
  report.source[f]=s
}
for(const file of ['journey.mjs','PLAN.md','edges.json','../temporal_vote/time.json'])report.source[file]=stamp(file)
export function trajectory(env,route){
 const {app,map:m,Nav}=env
 const nav=new Nav(m,m.data.routes[route.id])
 assert(!nav.stepFree)
 const ids=nav.routeFrom(nav.begin,30000)
 assert.equal(ids.at(-1),nav.goal)
 let w=nav.begin,events=0,last=null,swaps=0,gates=0
 const samples=[],steps=[]
 for(let j=0;j<ids.length;j++){
   const i=ids[j],p=m.xyz(i)
   if(j){
     const paid=w.paid
     w=m.walk(w,p[0]-w.point[0],p[2]-w.point[2],gap(p,w.point))
     if(w.paid!==paid)gates++
   }
   assert.equal(w.i,i)
   const f=label(app,m,i)
   assert(Number.isInteger(f))
   if(j&&f!==steps[j-1][3]){
     events++
     if(last&&last.from===f&&j-last.at<=4)swaps++
     last={at:j,from:steps[j-1][3]}
   }
   steps.push([...p,f])
   if(j%4===0||j===ids.length-1)samples.push({i,p,f,bank:w.paid,change:!!w.transferred})
 }
 assert.equal(gates,1)
 assert.equal(w.paid,nav.bank)
 return {samples,events,swaps,n:ids.length,hash:hash(JSON.stringify(steps))}
}

export function replay(env,t,seed,noise,lead,Type=ConfirmedCrossing,observe=null){
 const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
 const {app,map}=env,q=t.samples,start=q[0]
 const s=cellSurface(app,map,start.i,start.bank,start.change)
 const tracker=new Type(model,s,0,app,map)
 let u=0,v=0
 const stats={trips:1,ticks:q.length,pending:0,wrong:0,far:0,joint3:0,joint5:0,zone:0,end:0}
 for(let j=0;j<q.length;j++){
   const {p,f,bank,change}=q[j],old=j?q[j-1].p:p
   const a=p[0]-old[0],b=p[2]-old[2]
   let angle=0,k=1
   if(j&&noise){
     u=.84*u+noise*rand();v=.84*v+noise*rand()
     angle=.22*rand();k+=.14*rand()
   }
   const dx=k*(a*Math.cos(angle)-b*Math.sin(angle)),dz=k*(a*Math.sin(angle)+b*Math.cos(angle))
   const g=q[Math.min(q.length-1,j+lead)].f
   const before=s.point
   const r=tracker.step({station:map.data.station,ms:j*500,sensorMs:j*500,
     base:[p[0]+u,p[2]+v,g],reference:g,delta:[dx,dz],grid:j%2?null:{tick:j,candidates:[]}})
   assert(gap(s.point,before)<=1.50001)
   observe?.(j,r,s,q[j])
   if(r.status!=='mapped'){stats.pending++;continue}
   const zone=s.bank===bank&&s.transferred===change
   if(!zone)stats.zone++
   if(!s.accepts(f)){stats.wrong++;continue}
   const d=gap(r.point,p)
   if(d<=3)stats.joint3++
   if(d<=5)stats.joint5++
   else stats.far++
   if(j===q.length-1&&d<=1&&zone)stats.end++
 }
 assert.equal(stats.pending+stats.wrong+stats.far+stats.joint5,stats.ticks)
 return stats
}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
const app=await source(process.argv[2])
try{
 assert.equal(version(app),registry.engine)
 const original=await app.load('domain/physicalWalk')
 const root=app.path('artifacts/line1/dec25')
 for(const [id,folder,digest,script,engine] of configs){
   const st=app.locations.find(s=>s.id===id)
   const before=layers(app,st)
   assert.equal(before.digest,registry.rows.find(s=>s.id===id).digest)
   const enginePath=script&&resolve(root,script)
   if(script)assert.equal(hash(readFileSync(enginePath,'utf8').replaceAll('\r\n','\n')),engine)
   const mod=script?await import(pathToFileURL(enginePath)):original
   const staged={...app,StationSurface:mod.StationSurface,stationFloorLabel:mod.stationFloorLabel,
     path:(p,...rest)=>p==='public/line1-physical'?resolve(root,folder,...rest):
      script&&p==='src/domain/physicalWalk.ts'?enginePath:app.path(p,...rest)}
   const after=layers(staged,st)
   assert.equal(version(staged),engine);assert.equal(after.digest,digest)
   const envs=[{app,map:before.map,Nav:original.StationNavigator},
     {app:staged,map:after.map,Nav:mod.StationNavigator}]
   const routes=(await app.loadWalkRoutes(id)).filter(r=>r.boarding?.mode==='normal')
   const totals=report.stations[id]={original:before.digest,digest,engine,menus:routes.length,changed:0,
     events:[0,0],repeats:[0,0],cases:{}}
   for(const route of routes){
     const ts=envs.map(e=>trajectory(e,route))
     assert.equal(ts[0].n,ts[1].n)
     const changed=ts[0].hash!==ts[1].hash
     if(changed)totals.changed++
     for(const [i,t] of ts.entries()){
       totals.events[i]+=t.events;totals.repeats[i]+=t.swaps
     }
     const seed=parseInt(hash(route.id+'-walk-1225').slice(0,8),16)
     for(const noise of [0,.36,.72])for(const lead of [0,4]){
       const stats=totals.cases[noise+'-'+lead]??={old:{},trial:{},lost:0,won:0}
       const [a,b]=envs.map((e,i)=>replay(e,ts[i],seed,noise,lead))
       assert.equal(a.ticks,b.ticks)
       sum(stats.old,a);sum(stats.trial,b)
       if(a.end&&!b.end)stats.lost++
       if(!a.end&&b.end)stats.won++
       if(!changed&&JSON.stringify(a)!==JSON.stringify(b))console.log('off-path change',id,noise,lead)
     }
   }
   console.log(id,totals.menus,totals.changed,totals.events,totals.repeats)
   for(const [k,c] of Object.entries(totals.cases))console.log(k,c.old.joint5,c.trial.joint5,c.old.ticks,c.old.end,c.trial.end,c.lost,c.won)
 }
 const f=path('journey.json')
 if(!existsSync(f)&&process.argv.includes('--write'))writeFileSync(f,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(f))
}finally{await app.close()}
}
