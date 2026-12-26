import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {source,json,hash} from '../station_system/source.mjs'
import {primary} from '../station_system/inventory.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {catalog} from '../lift_link/catalog.mjs'
import {DoorPressure} from './live.mjs'

const app=await source(process.argv[2])
const trial=app.path('artifacts/line1/dec26'),pc=resolve(trial,'pc-joined')
const manifest=json(resolve(pc,'manifest.json'))
const engine=resolve(pc,'final.ts')
const {StationSurface,stationFloorLabel}=await import(pathToFileURL(engine))
assert.equal(hash(readFileSync(engine)),manifest.files['final.ts'])
const approved=json(resolve(pc,'verified.json'))
assert.equal(approved.engine,manifest.files['final.ts'])
const cases=['clean','drift','no-data','no-alert','opposite','impulse','gap','unavailable-door','wrong-zone','two-exits']
const out={synthetic:true,fieldVerified:false,byStation:{},totals:{},engine:manifest.files['final.ts']}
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
function trialRun(links,c,mode){
 const u=c.begin()
 const route=mode==='two-exits'?[...links,{...c,to:{...c.to,point:c.to.point.map((v,i)=>i===0?v+3:v)}}]:links
 const f=new DoorPressure(route)
 const dh=c.to.point[1]-c.from.point[1],d=Math.sign(dh)
 const n=Math.max(6,Math.ceil(Math.abs(dh)/1.4))
 const claims=[]
 if(mode==='wrong-zone')Object.defineProperty(u,'paid',{value:!c.paid})
 if(mode==='unavailable-door')u.reaches=()=>false
 for(let i=0;i<=n+13;i++){
   const t=Math.max(0,Math.min(1,(i-6)/n))
   const z=mode==='impulse'?Number(i>=7)*dh:t*dh+(mode==='drift'?.15*Math.sin(i*.51)+.012*i:0)
   const direction=i===10&&mode!=='no-alert'?(mode==='opposite'?-d:d):0
   const missing=mode==='no-data'||(mode==='gap'&&i===10)
   const result=f.update(u,{ms:i*500,sensorMs:i*500,hPa:missing?null:1004*Math.exp(-z/8434.5),direction})
   if(result)claims.push([i,result])
 }
 if(!claims.length)return 'held'
 if(!['clean','drift'].includes(mode))return 'false'
 if(claims.length!==1)return 'repeated'
 const [tick,answer]=claims[0]
 if(tick<6+n)return 'early'
 return answer.floor===c.to.floor&&gap(answer.point,c.to.point)<=.25?'right':'wrong'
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
    const row=out.byStation[st.id]={links:links.length,issues:data.issues,digest:world.row.digest}
    for(const c of links)for(const mode of cases){
     const key=mode+'_'+trialRun(links,c,mode)
     row[key]=(row[key]??0)+1
     out.totals[key]=(out.totals[key]??0)+1
    }
   }finally{data.dispose()}
 }
 assert.equal(Object.keys(out.byStation).length,105)
 out.count=Object.values(out.byStation).reduce((s,q)=>s+q.links,0)
 out.coverage=Object.values(out.byStation).filter(q=>q.links>0).length
 console.log(out.count,out.coverage,out.totals)
 const dest=new URL('./joined.json',import.meta.url)
 if(existsSync(dest))assert.deepEqual(json(dest),out)
 else writeFileSync(dest,JSON.stringify(out,null,1)+'\n',{flag:'wx'})
}finally{await app.close()}
