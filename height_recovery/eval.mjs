import {source,layers,hash,json} from '../station_system/source.mjs'
import {version,label} from '../floor_sync/windows.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {Forecast} from '../height_guard/forecast.mjs'
import {Recovery} from './live.mjs'
import {registered} from '../tread_link/live.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const path=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
const files=json(path('../sample_recovery/edges.json'))
const initial=json(path('../height_guard/forecast-first.json')).stations
const second=json(path('../height_guard/forecast-second.json')).stations
const oldNew=json(path('../height_guard/challenge.json')).stations
const independent=process.argv.includes('--independent')
const dev=process.argv.includes('--probe')
if(independent){
 const lock=json(path('lock.json'))
 for(const [k,v] of Object.entries(lock))assert.equal(stamp(k),v,k)
}
const keys=['PLAN.md','live.mjs','eval.mjs','../height_guard/lock.json','../height_guard/challenge.mjs',
 '../height_guard/challenge.json','../height_guard/follow.mjs']
const refs=json(path('../height_guard/lock.json'))
for(const [k,v] of Object.entries(refs))assert.equal(stamp('../'+k),v,k)
const report={source:Object.fromEntries(keys.map(k=>[k,stamp(k)])),stations:{}}
const ordinary={advance:59,pause:4,gap:83,lost:3,lag:2,noise:.36,angle:()=>.14}
const third={advance:47,pause:2,gap:73,lost:2,lag:3,noise:.36,angle:()=>-.12}
const unseen={advance:53,pause:3,gap:89,lost:3,lag:2,noise:.44,angle:j=>.18*Math.sin(.045*j)}
// This offline adapter drops the evaluator's level, routes, cell indices
// and destinations. A valid frame contains only observations up to now.
function receiver(pressure,config,Type){
 return class {
   constructor(...params){
     const e=this.estimator=new Type(...params)
     const s=e.surface,m=e.map,apply=s.move.bind(s)
     this.count=0;this.total=0;this.crosses=0
     s.move=(dx,dz)=>{
       const u=Math.round(dx/m.pitch),v=Math.round(dz/m.pitch)
       const i=e.cell,j=m.step(i,u,v)
       assert.equal(Math.abs(u)+Math.abs(v),1)
       assert(j>=0&&!m.blockers.has(j)&&registered(m,i,j))
       assert(!m.manualRun?.[j]||m.manualRun[i])
       assert(Number.isInteger(label(e.app,m,j)))
       this.total++
       this.count++
       const paid=s.bank,transfer=s.transferred
       const w=m.walk({i,point:s.point.slice(),paid,transferred:transfer,arrived:false},dx,dz,Math.hypot(dx,dz))
       const result=apply(dx,dz)
       assert.equal(w.i,j)
       assert.equal(w.paid,s.bank)
       assert.equal(!!w.transferred,s.transferred)
       if(paid!==s.bank)this.crosses++
       return result
     }
   }
   step({station,ms,base,delta}){
     const [a,b]=delta,j=ms/500,angle=config.angle(j)
     const c=Math.cos(angle),sn=Math.sin(angle)
     const ok=j%config.gap<config.gap-config.lost
     const sensorMs=ok?ms:null
     const s=this.estimator.surface,before=s.point.slice()
     this.count=0
     const r=this.estimator.step({station,ms,sensorMs,xy:ok?[base[0],base[1]]:[NaN,NaN],
       delta:ok?[a*c-b*sn,a*sn+b*c]:[NaN,NaN],pressure:ok?pressure[j]:null,pressureMs:sensorMs})
     if(!ok)assert.equal(r.status,'missing')
     if(!ok||Math.hypot(...delta)<.04){
        assert.deepEqual(s.point,before)
        assert.equal(this.count,0)
     }
     assert(this.count*this.estimator.map.pitch<=Math.min(1.5,1.8*Math.hypot(a,b)+.08)+1.e-6)
     return r
   }
 }
}
function simulate(samples,seed,lag){
 const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
 const scale=1+.12*random(),drift=.005*random()
 let bias=0
 return samples.map((_,j)=>{
   bias=.72*bias+.22*random()
   const u=samples[Math.max(0,j-lag)].p[1]-samples[0].p[1]
   return 1013*Math.exp(-(scale*u+bias+.08*random()+drift*.5*j)/8434.5)
 })
}
function score(env,t,seed,Type,noise){
 let active
 class Watch extends Type{constructor(...args){super(...args);active=this}}
 const metrics={hiddenLevel:0,both:0,visible:0,visibleLevel:0,missing:0,level_pending:0,unresolved:0,blocked:0,passBoth:0,diverged:0,recovered:0,within10s:0,unpaid:0,paid:0,other:0,transfer:0}
 const changes=t.turns.map(i=>({i,first:0}))
 Object.assign(metrics,{turns:changes.length,after:0,after3:0,after5:0,afterMissing:0,afterWrong:0,afterZone:0,turnRecovered:0,turnDelay:0})
 let bad=0
 const data=replay(env,t,seed,noise,0,Watch,(j,r,s,q)=>{
   const d=Math.hypot(s.point[0]-q.p[0],s.point[2]-q.p[2])
   const match=s.bank===q.bank&&s.transferred===q.change
   const hit=r.status==='mapped'&&s.accepts(q.f)&&d<=5
   if(j===0){assert(hit&&d<1e-6&&match);return}
   const window=changes.filter(c=>j>=c.i&&j<c.i+8)
   if(window.length){
     metrics.after++
     if(hit){
       metrics.after5++
       if(d<=3)metrics.after3++
       for(const c of window)if(!c.first)c.first=j-c.i+1
     }
     if(r.status==='missing')metrics.afterMissing++
     if(r.status==='mapped'){
       if(!s.accepts(q.f))metrics.afterWrong++
       if(!match)metrics.afterZone++
     }
   }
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
 metrics.turnRecovered=changes.filter(c=>c.first).length
 metrics.turnDelay=changes.reduce((sum,c)=>sum+c.first,0)
 for(const k of ['ticks','joint5','joint3'])data[k]--
 assert.equal(metrics.unpaid+metrics.paid+metrics.other+metrics.transfer,data.zone)
 assert.equal(metrics.missing+metrics.level_pending+metrics.unresolved+metrics.blocked,data.pending)
 const e=active.estimator
 return {...data,...metrics,repairs:e.repairs,longRepairs:e.longRepairs,alerts:e.alerts,cancels:e.cancels,
   corrections:e.corrections,updates:e.bearing.updates,plateau:e.plateauSteps,forecasts:e.forecasts,proactive:e.proactive,
   held:e.held??0,small:e.small??0,local:e.local??0,steps:active.total,crosses:active.crosses}
}

// Only this offline evaluator constructs the test journey. No goal, future
// positions, true cell IDs or true floor labels enter either estimator.
function select(routes,prefix){
 return routes.slice().sort((x,y)=>hash(prefix+x.id).localeCompare(hash(prefix+y.id)))
}
function fresh(env,routes){
 const a=select(routes,'cross-1225/')[0]
 const b=select(routes.filter(r=>r.id!==a.id),'deck-other-1225/')[0]
 const seen=new Set([trajectory(env,a).hash,trajectory(env,b).hash])
 for(const route of select(routes,'guard-turn-26/')){
   if(route.id===a.id||route.id===b.id)continue
   const t=trajectory(env,route)
   if(!seen.has(t.hash))return {route,t}
 }
 return null
}
function reversal(env,route,t){
 const {app,map:m,Nav}=env
 const n=new Nav(m,m.data.routes[route.id]),ids=n.routeFrom(n.begin,30000)
 const back=independent?16:24,choices=[]
 for(let end=28;end<ids.length-12;end+=4){
  const first=end-back
  const a=m.xyz(ids[first]),b=m.xyz(ids[end])
  if(Math.abs(Math.hypot(a[0]-b[0],a[2]-b[2])-back*m.pitch)>1e-6)continue
  const w=t.samples[end/4]
  let valid=true
  for(let k=first;k<=end;k++){
    const i=ids[k],v=m.xyz(i)
    if(m.blockers.has(i)||m.manualRun?.[i]||Math.abs(v[1]-a[1])>.01||label(app,m,i)!==w.f){valid=false;break}
    if(k%4===0){
     const r=t.samples[k/4]
     if(r.i!==i||r.bank!==w.bank||r.change!==w.change){valid=false;break}
    }
    if(k===first)continue
    const j=ids[k-1],dx=m.cells[4*i]-m.cells[4*j],dz=m.cells[4*i+1]-m.cells[4*j+1]
    if(Math.abs(dx)+Math.abs(dz)!==1||m.step(i,-dx,-dz)!==j||m.step(j,dx,dz)!==i||!registered(m,i,j)){
      valid=false;break
    }
  }
  if(valid)choices.push(end)
 }
 if(!choices.length)return null
 const end=choices.sort((a,b)=>Math.abs(a-ids.length/(independent?3:2))-Math.abs(b-ids.length/(independent?3:2)))[0]
 const loop=[...ids.slice(end-back,end).reverse(),...ids.slice(end-back+1,end+1)]
 assert.equal(loop.length,2*back)
 const walk=[...ids.slice(0,end+1),...loop,...ids.slice(end+1)]
 const samples=[]
 let w=n.begin,entry,paid=0
 for(let j=0;j<walk.length;j++){
  const i=walk[j],p=m.xyz(i)
  if(j){
    const x=p[0]-w.point[0],z=p[2]-w.point[2],old=w.paid
    w=m.walk(w,x,z,Math.hypot(x,z))
    if(old!==w.paid)paid++
  }
  assert.equal(w.i,i)
  if(j===end)entry=[w.paid,!!w.transferred]
  if(j>end&&j<=end+2*back)assert.deepEqual([w.paid,!!w.transferred],entry)
  if(j%4===0||j===walk.length-1){
    const q={i,p,f:label(app,m,i),bank:w.paid,change:!!w.transferred}
    if(j<=end||j>end+2*back)assert.deepEqual(q,t.samples[samples.length-(j>end?back/2:0)])
    samples.push(q)
  }
 }
 assert.equal(paid,1);assert.equal(w.i,n.goal);assert.equal(w.paid,n.bank)
 return {samples,turns:[end/4+1,end/4+back/4+1]}
}

function gaps(t,c){
 const samples=[],turns=[]
 for(let j=0;j<t.samples.length;j++){
   if(t.turns?.includes(j))turns.push(samples.length)
   samples.push(t.samples[j])
   if(j&&j%c.advance===0)for(let a=0;a<c.pause;a++)samples.push(t.samples[j])
 }
 return {samples,turns}
}
const plain={...ordinary,advance:Infinity,gap:Infinity,lost:0,lag:0,angle:()=>0}
const app=await source(process.argv[2])
try{
 assert.equal(version(app),files.engine)
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 for(const st of app.locations.filter(s=>initial[s.id])){
   if(dev&&!['st-1811','st-0150','st-0156','st-1803','st-1718','st-1906','st-0159'].includes(st.id))continue
   const {map,digest}=layers(app,st)
   assert.equal(digest,files.rows.find(r=>r.id===st.id).digest)
   const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const env={app,map,Nav},entry=report.stations[st.id]={}
   function pair(key,t,seed,c,ref){
     const u=gaps(t,c),pressure=simulate(u.samples,seed^0x6c8324c1,c.lag)
     const evaluate=C=>score(env,u,seed,receiver(pressure,c,C),c.noise)
     const base=evaluate(Forecast),after=evaluate(Recovery)
     if(!independent)for(const [k,v] of Object.entries(ref))assert.equal(base[k],v,st.id+' '+key+' '+k)
     for(const k of ['ticks','missing','after','afterMissing','turns'])assert.equal(base[k],after[k])
     if(dev)console.log(st.id,key,base.joint5,after.joint5,'end',base.end,after.end,'held',after.held,'small',after.small,'local',after.local)
     entry[key]={base,after}
   }
   if(!independent){
     const a=select(routes,'cross-1225/')[0]
     const b=select(routes.filter(r=>r.id!==a.id),'deck-other-1225/')[0]
     for(const [key,m,tag,ref] of [['first',a,'-transfer-2512',initial],['second',b,'-deck-alternate-1225',second]]){
       const t=trajectory(env,m)
       const seed=parseInt(hash(m.id+tag).slice(0,8),16)
       pair(key,t,seed,plain,ref[st.id].forecast)
       pair(key+'_lag',t,seed,ordinary,ref[st.id].lag_forecast)
     }
   }
   const menu=fresh(env,routes)
   if(!menu){
     assert.equal(Object.keys(oldNew[st.id]).length,0)
     continue
   }
   const {route,t}=menu
   const seed=parseInt(hash(route.id+(independent?'-recovery-fresh-26':'-turn-guard-26')).slice(0,8),16)
   for(const [name,v] of [['direct',t],['turn',reversal(env,route,t)]]){
     assert(v)
     pair(name,v,seed,independent?unseen:third,oldNew[st.id][name+'_forecast'])
   }
   if(!dev&&Object.keys(report.stations).length%20===0)console.log(Object.keys(report.stations).length)
 }
 if(!dev){
   assert.equal(Object.keys(report.stations).length,100)
   const dest=path(independent?'independent.json':'fixed.json')
   if(process.argv.includes('--write')&&!existsSync(dest))writeFileSync(dest,JSON.stringify(report)+'\n',{flag:'wx'})
   else assert.deepEqual(report,json(dest))
 }
}finally{await app.close()}
