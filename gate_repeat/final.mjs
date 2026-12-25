import {tally} from '../route_refresh/rolling.mjs'
import {replaySteps as roll} from '../route_refresh/phase.mjs'
import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {resolve} from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import {readFileSync,existsSync,writeFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const original=json(file('../route_refresh/rolling.json')),edges=json(file('../sample_recovery/edges.json'))
const batch=process.argv.includes('--second')?1:0
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25'),folder=resolve(dir,'pc-check')
const engine=resolve(folder,'final.ts')
const report={engine:stamp(engine),base:original.engine,simulation:stamp(file('../route_refresh/rolling.mjs')),
 check:stamp(file('final.mjs')),replay:stamp(file('../route_refresh/phase.mjs')),stations:{},total:{}}
try{
 assert.equal(version(app),original.engine)
 assert.equal(report.simulation,original.code)
 assert.equal(report.engine,'d0146ea378d84edd6a62f0db46e39919be0787dc7297d589f5e409f006d50161')
 const {StationNavigator,offset,StationSurface}=await import(pathToFileURL(engine))
 const manifest=resolve(folder,'manifest.json')
 report.package=stamp(manifest)
 assert.equal(report.package,'b0010a076da8066d6bb202b2766af14a51037534d9155bd5a73c67faef7b50cf')
 const {stages}=json(manifest)
 assert.equal(Object.keys(stages).length,3)
 stages['st-1019']=['connector-check/fare','d9f4b0d2f0a3621880078b3122002492badcf6a4733a1cbe484bffb9b49ceef8']
 report.changed=stages['st-1019'][1]
 const output=resolve(dir,'gate-repeat')
 mkdirSync(output,{recursive:true})
 const {simulate}=await import(pathToFileURL(app.path('scripts/expand-validate.mjs')))
 const all=[]
 for(const [number,st] of app.locations.filter(s=>s.key.startsWith('l1-')).entries()){
   if(number%2!==batch)continue
   const prior=json(resolve(dir,'rolling-01',st.id+'.json'))
   const selected=prior.rows
   if(!selected.length)continue
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding)
   assert.deepEqual(routes.map(r=>r.id),prior.rows.map(r=>r.id))
   assert.equal(prior.code,report.simulation)
   const overlay=stages[st.id]
   const env={...app,StationSurface,path:(p,...a)=>overlay&&p==='public/line1-physical'?resolve(dir,overlay[0],...a):app.path(p,...a)}
   const {map,digest}=layers(env,st)
   assert.equal(digest,overlay?overlay[1]:prior.digest)
   assert.equal(prior.digest,edges.rows.find(r=>r.id===st.id).digest)
   const cache=resolve(output,'final-'+st.id+'.json')
   let rows=[]
   if(existsSync(cache)&&process.argv.includes('--resume')){
     const r=json(cache)
     assert.equal(r.engine,report.engine);assert.equal(r.check,report.check);assert.equal(r.digest,digest)
     assert.deepEqual(r.rows.map(x=>x.id),selected.map(x=>x.id))
     rows=r.rows
   }else{
     for(const r of selected){
       const n=new StationNavigator(map,map.data.routes[r.id])
       const a=roll(n,offset)
       {
          const p=n.routeFrom(n.begin,30000)
          assert.equal(p.at(-1),n.goal)
          const t=simulate(n,p,null),d=simulate(n,p,{})
          assert.equal(t.paid,1);assert(d.off)
          assert.equal(t.rides,d.rides)
          if(a.state==='arrived')assert.equal(t.rides,a.rides)
          a.checked=true
       }
       if(a.state==='arrived'){
         assert.equal(a.paid,1)
         if(r.mode==='normal')assert.equal(a.rides,0)
         if(r.state==='arrived')assert.equal(a.rides,r.rides)
       }
       rows.push({id:r.id,mode:r.mode,...a})
     }
     const record={engine:report.engine,check:report.check,digest,rows}
     if(!existsSync(cache)&&process.argv.includes('--write'))writeFileSync(cache,JSON.stringify(record),{flag:'wx'})
     else assert.deepEqual(json(cache),record)
   }
   const v=tally(rows)
   v.dual=rows.filter(r=>r.checked).length
   v.backtracks=rows.filter(r=>r.backtrack).length
   v.stepsChanged=selected.filter((r,i)=>r.steps!==rows[i].steps).length
   all.push(...rows)
   report.stations[st.id]=v
   if(v.failed||v.backtracks||Object.keys(report.stations).length%10===0)console.log(st.id,v.menus,v.arrived,v.failed,v.stepsChanged,v.backtracks)
 }
 report.total=tally(all)
 assert.equal(Object.keys(report.stations).length,51)
 console.log(report.total,all.filter(r=>r.backtrack).length)
 assert.equal(report.total.failed,0)
 assert(!all.some(r=>r.backtrack))
 assert.equal(all.length,json(file('../route_refresh/final-'+batch+'.json')).total.menus)
 const target=file('final-'+batch+'.json')
 if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(target))
}finally{await app.close()}
