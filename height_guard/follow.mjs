import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {Plateau,Forecast} from './forecast.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const path=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
const files=json(path('../sample_recovery/edges.json'))
const prior=json(path('../continuity/cross.json'))
const next=process.argv.includes('--alternate')
const report={source:{},stations:{},total:{}}
const target=next?'second.json':'first.json'

const base=json(path('../surface_height/'+target))
for(const [k,v] of Object.entries(base.source)){
 const f='../surface_height/'+k
 assert.equal(stamp(f),v)
 report.source[f]=v
}
for(const f of ['PLAN.md','FOLLOWUP.md','forecast.mjs','follow.mjs','live.mjs',target,'../surface_height/'+target])report.source[f]=stamp(f)
function simulate(samples,seed,stress){
 const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
 const scale=1+.12*random(),drift=.005*random()
 let bias=0
 return samples.map((_,j)=>{
   bias=.72*bias+.22*random()
   const u=samples[Math.max(0,j-(stress?2:0))].p[1]-samples[0].p[1]
   return 1013*Math.exp(-(scale*u+bias+.08*random()+drift*.5*j)/8434.5)
 })
}
function receiver(pressure,stress,SurfaceHeight){
 return class {
  constructor(...args){this.estimator=new SurfaceHeight(...args)}
  get repairs(){return this.estimator.repairs}
  get longRepairs(){return this.estimator.longRepairs}
  get alerts(){return this.estimator.alerts}
  get extra(){
   const e=this.estimator
   return e.bearing?{cancels:e.cancels,corrections:e.corrections,updates:e.bearing.updates,plateau:e.plateauSteps,forecasts:e.forecasts??0,proactive:e.proactive??0}:{}
  }
  step({station,ms,base,delta}){
   const [a,b]=delta,j=ms/500
   const c=Math.cos(.14),s=Math.sin(.14)
   const sensorMs=stress&&j%83>=80?null:ms
   const r=this.estimator.step({station,ms,sensorMs,xy:sensorMs===null?[NaN,NaN]:[base[0],base[1]],
    delta:sensorMs===null?[NaN,NaN]:stress?[a*c-b*s,a*s+b*c]:[a,b],
    pressure:sensorMs===null?null:pressure?.[j],pressureMs:sensorMs})
   if(sensorMs===null)assert.equal(r.status,'missing')
   return r
  }
 }
}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
function score(env,t,seed,Type){
 let active
 class Watch extends Type{constructor(...args){super(...args);active=this}}
 const metrics={hiddenLevel:0,both:0,visible:0,visibleLevel:0,missing:0,level_pending:0,unresolved:0,blocked:0,passBoth:0,diverged:0,recovered:0,within10s:0,unpaid:0,paid:0,other:0,transfer:0}
 let bad=0
 const data=replay(env,t,seed,.36,0,Watch,(j,r,s,q)=>{
   const d=Math.hypot(s.point[0]-q.p[0],s.point[2]-q.p[2])
   const match=s.bank===q.bank&&s.transferred===q.change
   const hit=r.status==='mapped'&&s.accepts(q.f)&&d<=5
   if(j===0){assert(hit&&d<1e-6&&match);return}
   if(r.status==='mapped'){
     metrics.visible++
     if(s.accepts(q.f))metrics.visibleLevel++
     else if(d>5)metrics.both++
   }else if(!s.accepts(q.f))metrics.hiddenLevel++
   if(hit){
     if(bad>=4){metrics.recovered++;if(bad<=20)metrics.within10s++}
     if(match)metrics.passBoth++
     bad=0
   }else if(++bad===4)metrics.diverged++
   if(r.status!=='mapped'){metrics[r.status]++;return}
   if(s.bank!==q.bank){
     if(s.bank<0)metrics.unpaid++
     else if(q.bank<0)metrics.paid++
     else metrics.other++
   }else if(!match)metrics.transfer++
 })
 for(const k of ['ticks','joint5','joint3'])data[k]--
 assert.equal(metrics.unpaid+metrics.paid+metrics.other+metrics.transfer,data.zone)
 assert.equal(metrics.missing+metrics.level_pending+metrics.unresolved+metrics.blocked,data.pending)
 return {...data,...metrics,repairs:active.repairs,longRepairs:active.longRepairs,alerts:active.alerts,...active.extra}
}
const app=await source(process.argv[2])
try{
 assert.equal(version(app),files.engine)
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 const rank=r=>hash('cross-1225/'+r.id)
 const first=(routes,key)=>routes.slice().sort((x,y)=>key(x).localeCompare(key(y)))[0]
 const order=x=>hash('deck-other-1225/'+x.id)
 const dev=process.argv.includes('--quick')
 let count=0
 for(const st of app.locations.filter(s=>prior.stations[s.id])){
   const old=prior.stations[st.id]
   if(dev&&old.after.end&&old.after.joint5>=old.before.joint5&&old.after.joint5>=.95*old.after.ticks)continue
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const orig=first(routes,rank)
   const route=next?first(routes.filter(r=>r.id!==orig.id),order):orig
   if(!route){console.log('no other menu',st.id);continue}
   const {map,digest}=layers(app,st)
   assert.equal(digest,files.rows.find(row=>row.id===st.id).digest)
   const env={app,map,Nav},t=trajectory(env,route)
   const identical=next&&trajectory(env,orig).hash===t.hash
   const seed=parseInt(hash(route.id+(next?'-deck-alternate-1225':'-transfer-2512')).slice(0,8),16)
   const stress={samples:t.samples.flatMap((s,i)=>i&&i%59===0?[s,s,s,s,s]:[s])}
   const entry=report.stations[st.id]={identical}
   for(const [flag,u] of [[false,t],[true,stress]]){
     const pressure=simulate(u.samples,seed^0x6c8324c1,flag)
     const variants=[['forecast',Forecast]]
     if(flag)variants.push(['plateau',Plateau])
     for(const [mode,Type] of variants){
       const key=(flag?'lag_':'')+mode
       const a=score(env,u,seed,receiver(pressure,flag,Type))
       const original=base.stations[st.id][flag?'lag_safe':'safe']
       if(mode==='safe')assert.deepEqual(a,original)
       else{
         assert.equal(a.missing,original.missing)
         assert.equal(a.ticks,original.ticks)
       }
       entry[key]=a;sum(report.total[key]??={},a)
     }
   }
   if(dev) console.log(st.id,...Object.values(entry).slice(1).map(x=>x.joint5+(x.end?'*':'')))
   if(++count%20===0)console.log(count)
 }
 for(const [k,x] of Object.entries(report.total))console.log(k,x.joint3,x.joint5,x.ticks,'end',x.end,'wrong',x.wrong,'zone',x.zone,'pending',x.pending,'recovered',x.recovered,x.diverged)
 if(!dev){
   const f=path('forecast-'+target)
   if(!existsSync(f)&&process.argv.includes('--write'))writeFileSync(f,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
   else assert.deepEqual(report,json(f))
 }
}finally{await app.close()}
