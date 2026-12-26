import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {source,json,hash} from '../station_system/source.mjs'
import {primary} from '../station_system/inventory.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {catalog} from '../lift_link/catalog.mjs'
import {InertialContext,resolveLanding,startingDoors} from './candidate.mjs'

import {checkDrift} from './offsets.mjs'
const rounded=process.argv[3]==='--round'
const drift=rounded||process.argv[3]==='--walk'
const app=await source(process.argv[2])
const trial=app.path('artifacts/line1/dec26'),pc=resolve(trial,'pc-joined')
const manifest=json(resolve(pc,'manifest.json'))
const used=drift?resolve(trial,'pc-stepfree'):pc
const engine=resolve(used,'final.ts')
const version=json(resolve(used,'manifest.json'))
const {StationSurface:Base,stationFloorLabel}=await import(pathToFileURL(engine))
class StepFreeSurface extends Base{
 walk(w,x,z,d){return super.walk(w,x,z,d,true)}
}
const StationSurface=drift?StepFreeSurface:Base
assert.equal(hash(readFileSync(engine)),version.files['final.ts'])
for(const k of ['extra','stages','cheongnyangni','singil','kwWalk'])assert.deepEqual(version[k],manifest[k])
const approved=json(resolve(pc,'verified.json'))
assert.equal(approved.engine,manifest.files['final.ts'])

const out={actualStationTracks:0,synthetic:true,fieldVerified:false,byStation:{},totals:{},engine:version.files['final.ts']}
if(drift)out.radii={}
const misses={}
const getPath=(id,k)=>{
 const s=manifest.extra[id]
 const base=app.path('public/line1-physical',id,k)
 if(s&&(s.updated??['walk.json']).includes(k))return resolve(pc,k==='walk.json'?s.path:s.binary??s.path,k)
 if(id==='st-0158'&&k==='walk.json')return resolve(trial,'local-gaps/st-0158/walk.json')
 if(id==='st-1032'&&k==='walk.json')return resolve(pc,'singil.json')
 return manifest.stages[id]?resolve(trial,'../dec25',manifest.stages[id][0],id,k):base
}
function guro(env,map){
 const check=json(resolve(trial,'guro-platform/trial-transfer.json'))
 assert.equal(check.ok.length,56)
 assert.equal(check.failed.length,0)
 assert.equal(check.inventory.length,10)
 const g=json(resolve(trial,'guro-platform/geometry.json'))
 for(const k of Object.keys(g.files))assert.equal(hash(readFileSync(getPath('st-1701',k))),g.files[k])
 const spot=(p,f)=>{
  const i=map.nearest(p,.05)
  assert(i>=0&&map.floor(i)===f)
  const point=map.xyz(i)
  return {i,point,floor:env.stationFloorLabel('st-1701',f,point[1],point[2])}
 }
 return check.inventory.map(q=>{
   assert(q.paid)
   const from=spot(q.upper,q.fromFloor),to=spot(q.lower,q.toFloor)
   return {id:'st-1701',from,to,paid:true,approachable:s=>s.reaches(from.i),
    begin:()=>cellSurface(env,map,from.i,0),arrival:s=>cellSurface(env,map,to.i,s.bank,s.transferred)}
 })
}
try{
 for(const st of app.locations){
   const env={...app,StationSurface,stationFloorLabel}
   let world
   if(st.key.startsWith('l1-')){
    const [raw,buf,scene]=['walk.json','surface.bin','scene.bin'].map(k=>readFileSync(getPath(st.id,k)))
    const doc=JSON.parse(raw)
    const expected=approved.requests[st.id]
    for(const [key,buf0] of Object.entries({'walk.json':raw,'scene.bin':scene,'surface.bin':buf}))if(expected[key])assert.equal(hash(buf0),expected[key])
    assert.equal(doc.station,st.id)
    const map=new StationSurface(doc,buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength))
    world={map,row:{digest:hash([raw,scene,buf].map(hash).join('/'))}}
   }else world=primary(env,st)
   const data=await catalog(env,st,world)
   try{
    const links=[...data.links]
    if(st.id==='st-1701')links.push(...guro(env,world.map))
    if(drift)checkDrift(links,out.radii,rounded,rounded?misses:null)
    const records=links.map(link=>{
      const unit=link.begin()
      const options=startingDoors(links,unit)
      assert(options.includes(link))
      const d=Math.sign(link.to.point[1]-link.from.point[1])
      const match=resolveLanding(options,d)
      const opposite=resolveLanding(options,-d)
      const tryArm=(dir,press=false,wrongZone=false)=>{
        const s=new InertialContext(links)
        if(wrongZone)Object.defineProperty(unit,'paid',{value:!link.paid})
        for(let i=0;i<2;i++)assert.equal(s.update(unit,i*500,0,press),null)
        return s.update(unit,1000,dir,false)
      }
      assert.deepEqual(tryArm(d),match)
      assert.deepEqual(tryArm(-d),opposite)
      assert.equal(tryArm(0),null)
      assert.equal(tryArm(d,true),null)
      assert.equal(tryArm(d,false,true),null)
      if(match)assert.equal(match.floor,link.to.floor)
      const one=new Set(options.map(c=>c.to.floor)).size===1
      return {one,onlyAfterSign:!one&&!!match,ambiguous:!match,
              noPoint:!!match&&!match.point,reverseAlso:!!opposite}
    })
    const metrics={links:links.length}
    for(const key of ['one','onlyAfterSign','ambiguous','noPoint','reverseAlso']){
      metrics[key]=records.filter(r=>r[key]).length
      out.totals[key]=(out.totals[key]??0)+metrics[key]
    }
    out.byStation[st.id]=metrics
   }finally{data.dispose()}
 }
 assert.equal(Object.keys(out.byStation).length,105)
 out.count=Object.values(out.byStation).reduce((s,q)=>s+q.links,0)
 out.coverage=Object.values(out.byStation).filter(q=>q.links>0).length
 assert.equal(out.count,514)
 assert.equal(out.totals.one+out.totals.onlyAfterSign+out.totals.ambiguous,514)
 console.log(out.count,out.coverage,out.totals)
 if(drift)console.log(out.radii)
 if(rounded)console.log(misses)
 const dest=new URL(rounded?'./round.json':drift?'./offsets.json':'./geometry.json',import.meta.url)
 if(existsSync(dest))assert.deepEqual(json(dest),out)
 else writeFileSync(dest,JSON.stringify(out,null,1)+'\n',{flag:'wx'})
}finally{await app.close()}
