import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {ConfirmedCrossing} from '../floor_agreement/conservative.mjs'
import {ConnectedWalk} from './live.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const path=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
const sig='8a4f373b0a8d5732d0d7bbbaf2764f9a4805e3c883e74d007bc3f34fe490580d'
assert.equal(stamp('live.mjs'),sig)
const files=json(path('../sample_recovery/edges.json'))
const prior=json(path('report.json'))
const detail=process.argv.includes('--inspect')
const report={source:{},stations:{},total:{}}
for(const name of ['CROSS.md','cross.mjs','report.json','../sample_recovery/edges.json'])report.source[name]=stamp(name)
for(const [name,f] of Object.entries(prior.source))assert.equal(stamp(name),f)
function lag(C){
 return class extends C{
  levels=[]
  step(frame){
    const {base,delta:[a,b],ms}=frame
    this.levels.push(base[2]);if(this.levels.length>5)this.levels.shift()
    const f=this.levels[0],c=Math.cos(.14),s=Math.sin(.14)
    const missing=ms/500%83>=80
    const v=super.step({...frame,delta:[a*c-b*s,a*s+b*c],base:[base[0],base[1],f],reference:f,
      sensorMs:missing?null:ms})
    if(missing)assert.equal(v.status,'missing')
    return v
  }
 }
}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
function score(env,t,seed,Type,noise){
 const zone={missing:0,unpaid:0,paid:0,other:0,transfer:0,badEnd:0,passBoth:0,zoneUnknown:0}
 const data=replay(env,t,seed,noise,0,Type,(j,r,s,q)=>{
   if(r.status==='missing')zone.missing++
   if(j===t.samples.length-1&&r.status==='mapped'&&(s.bank!==q.bank||s.transferred!==q.change))zone.badEnd++
   if(r.status!=='mapped'){zone.zoneUnknown++;return}
   if(s.bank!==q.bank){
     if(s.bank<0)zone.unpaid++
     else if(q.bank<0)zone.paid++
     else zone.other++
   }else if(s.transferred!==q.change)zone.transfer++
   else if(s.accepts(q.f)&&Math.hypot(s.point[0]-q.p[0],s.point[2]-q.p[2])<=5)zone.passBoth++
 })
 assert.equal(zone.unpaid+zone.paid+zone.other+zone.transfer,data.zone)
 assert.equal(zone.zoneUnknown,data.pending)
 return {...data,...zone}
}
const app=await source(process.argv[2])
try{
 assert.equal(version(app),files.engine)
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 const rank=r=>hash('cross-1225/'+r.id)
 let count=0
 for(const st of app.locations.filter(s=>s.key.startsWith('l1-')&&!!prior.stations[s.id]===detail)){
   const {map,digest}=layers(app,st)
   assert.equal(digest,files.rows.find(row=>row.id===st.id).digest)
   const env={app,map,Nav}
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const selected=detail?routes:routes.sort((x,y)=>rank(x)<rank(y)?-1:rank(x)>rank(y)?1:0).slice(0,1)
   assert(selected.length>0)
   const entry=report.stations[st.id]={}
   for(const route of selected){
     const t=trajectory(env,route)
     const seed=parseInt(hash(route.id+(detail?'-walk-1225':'-transfer-2512')).slice(0,8),16)
     const stress={samples:t.samples.flatMap((s,i)=>i&&i%59===0?[s,s,s,s,s]:[s])}
     for(const [k,C,u,noise] of [['before',ConfirmedCrossing,t,.36],['after',ConnectedWalk,t,.36],
         ...(detail?[['strong',ConnectedWalk,t,.72]]:[['skewBefore',lag(ConfirmedCrossing),stress,.36],['skewAfter',lag(ConnectedWalk),stress,.36]])]){
       const a=score(env,u,seed,C,noise)
       sum(entry[k]??={},a);sum(report.total[k]??={},a)
     }
   }
   if(detail)for(const [k,phase,key] of [['before','baseline','0.36-0'],['after','live','0.36-0'],['strong','live','0.72-0']]){
     const r=prior.stations[st.id].cases[key][phase]
     for(const d of ['trips','joint3','joint5','zone','end','pending'])assert.equal(r[d],entry[k][d])
   }
   if(++count%20===0)console.log(count)
 }
 assert.equal(count,detail?2:100)
 console.log(report.total)
 const f=path(detail?'zones.json':'cross.json')
 if(!existsSync(f)&&process.argv.includes('--write'))writeFileSync(f,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(f))
}finally{await app.close()}
