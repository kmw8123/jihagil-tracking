import {tally} from './rolling.mjs'
import {replaySteps as roll} from './phase.mjs'
import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {resolve} from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import {readFileSync,existsSync,writeFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const original=json(file('rolling.json')),edges=json(file('../sample_recovery/edges.json'))
const regression=process.argv.includes('--rest')
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25'),folder=resolve(dir,'rolling-fix')
const engine=resolve(folder,'tail.ts')
const report={engine:stamp(engine),base:original.engine,simulation:stamp(file('rolling.mjs')),
 check:stamp(file('tail.mjs')),replay:stamp(file('phase.mjs')),stations:{},total:{}}
try{
 assert.equal(version(app),original.engine)
 assert.equal(report.simulation,original.code)
 assert.equal(report.engine,'179ba57a3101c370fcaab554753fd5321a0096c5ef06d2254eb76cfa0b6c5d76')
 const {StationNavigator,offset,StationSurface}=await import(pathToFileURL(engine))
 const all=[]
 for(const st of app.locations.filter(s=>s.key.startsWith('l1-'))){
   const prior=json(resolve(dir,'rolling-01',st.id+'.json'))
   const selected=prior.rows.filter(r=>(r.state==='arrived')===regression)
   if(!selected.length)continue
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding)
   assert.deepEqual(routes.map(r=>r.id),prior.rows.map(r=>r.id))
   assert.equal(prior.code,report.simulation)
   const {map,digest}=layers({...app,StationSurface},st)
   assert.equal(digest,prior.digest)
   assert.equal(digest,edges.rows.find(r=>r.id===st.id).digest)
   const cache=resolve(folder,(regression?'tail-rest-':'tail-focus-')+st.id+'.json')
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
       if(a.state==='arrived'){
         assert.equal(a.paid,1)
         if(r.mode==='normal')assert.equal(a.rides,0)
         if(regression)assert.equal(a.rides,r.rides)
       }
       rows.push({id:r.id,mode:r.mode,...a})
     }
     const record={engine:report.engine,check:report.check,digest,rows}
     if(!existsSync(cache)&&process.argv.includes('--write'))writeFileSync(cache,JSON.stringify(record),{flag:'wx'})
     else assert.deepEqual(json(cache),record)
   }
   const v=tally(rows)
   v.backtracks=rows.filter(r=>r.backtrack).length
   v.stepsChanged=selected.filter((r,i)=>r.steps!==rows[i].steps).length
   all.push(...rows)
   report.stations[st.id]=v
   if(!regression||v.failed||Object.keys(report.stations).length%25===0)console.log(st.id,v.menus,v.arrived,v.failed,v.stepsChanged,v.backtracks)
 }
 report.total=tally(all)
 assert.equal(all.length,regression?original.total.arrived:original.total.failed)
 console.log(report.total,all.filter(r=>r.backtrack).length)
 const target=file(regression?'tail-rest.json':'tail.json')
 if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(target))
}finally{await app.close()}
