// Pair the same measured station geometry and menu sequence with identical
// synthetic input. Use separate runs for recognition-only and route changes.
import {layers,source,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {ConnectedWalk} from '../continuity/live.mjs'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(file(f),'utf8').replaceAll('\r\n','\n'))
const base=json(file('../continuity/report.json'))
for(const [path,value] of Object.entries(base.source))assert.equal(stamp('../continuity/'+path),value)
const id='st-1005'
const app=await source(process.argv[2])
try{
 const st=app.locations.find(s=>s.id===id)
 assert.equal(version(app),json(file('../sample_recovery/edges.json')).engine)
 const root=app.path('artifacts/line1/dec25/daebang-fare'),ts=resolve(root,'combined.ts')
 const report={code:stamp('fare.mjs'),tracker:stamp('../continuity/live.mjs'),engine:hash(readFileSync(ts)),results:{}}
 assert.equal(report.engine,'1a32c42d1d8f86575e80039047125130c76ba1cc981f324891eee6671baf3d26')
 const mod=await import(pathToFileURL(ts))
 const other={...app,StationSurface:mod.StationSurface,stationFloorLabel:mod.stationFloorLabel,
   path:(p,...a)=>p==='public/line1-physical'?resolve(root,'combined',...a):app.path(p,...a)}
 const {map:m,digest}=layers(other,st)
 assert.equal(digest,'4211dca4afd3c489a12bd82e2efda54a4121932b25e05d7a96cad16e75aac9e7')
 const {map:prior,digest:old}=layers(app,st)
 assert.equal(old,json(file('../sample_recovery/edges.json')).rows.find(r=>r.id===id).digest)
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 const main={app,map:prior,Nav},combined={app:other,map:m,Nav:mod.StationNavigator}
 const r={...app,StationSurface:mod.StationSurface}
 const {map:only}=layers(r,st)
 const gaps=m.data.gates.map(g=>g.readerGaps)
 assert(gaps.some(x=>x?.length))
 for(const [i,gate] of only.data.gates.entries())if(gaps[i]){
   assert.deepEqual(gate.lane,m.data.gates[i].lane)
   gate.readerGaps=gaps[i]
 }
 const reader={app:r,map:only,Nav}
 const routes=(await app.loadWalkRoutes(id)).filter(r=>r.boarding?.mode==='normal')
 assert.equal(routes.length,60)
 for(const r of routes){
   const t=trajectory(main,r),u=trajectory(combined,r)
   assert.equal(t.n,u.n)
   const seed=parseInt(hash(r.id+'-walk-1225').slice(0,8),16)
   for(const noise of [0,.36,.72])for(const lead of [0,4]){
     const key=noise+'-'+lead
     const count=report.results[key]??={}
     for(const [name,e,data] of [['reader',reader,t],['combined',combined,u]]){
       let unpaid=0,early=0,transfer=0,badEnd=0
       const b=replay(e,data,seed,noise,lead,ConnectedWalk,(j,v,s,q)=>{
          if(v.status!=='mapped')return
          if(s.bank<0&&q.bank>=0)unpaid++
          if(s.bank>=0&&q.bank<0)early++
          if(s.transferred!==q.change)transfer++
          if(j===data.samples.length-1&&(s.bank!==q.bank||s.transferred!==q.change))badEnd++
       })
       const a=count[name]??={}
       for(const [k,v] of Object.entries({...b,unpaid,early,transfer,badEnd}))a[k]=(a[k]??0)+v
     }
   }
 }
 for(const [k,row] of Object.entries(report.results)){
   const a=base.stations[id].cases[k].live
   for(const f of ['ticks','wrong','joint5','joint3','far','pending'])assert.equal(row.reader[f],a[f])
   console.log(k,...[a,row.reader,row.combined].map(q=>[q.joint5,q.zone,q.end,q.badEnd]))
 }
 const target=file('fare.json')
 if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(target))
}finally{await app.close()}
