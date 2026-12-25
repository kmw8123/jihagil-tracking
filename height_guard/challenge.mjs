import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {SafeHeight} from '../surface_height/safe.mjs'
import {Forecast} from './forecast.mjs'
import {registered} from '../tread_link/live.mjs'
import {label} from '../floor_sync/windows.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const path=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))
const files=json(path('../sample_recovery/edges.json'))
const prior=json(path('../continuity/cross.json'))
const lock=stamp('lock.json')
assert.equal(lock,'ee156b8a2c454ce3933c4d8ff79ae53d471cb07d114385d10084748b1d43c7b7')
for(const [k,v] of Object.entries(json(path('lock.json'))))assert.equal(stamp('../'+k),v,k)
const report={source:{'lock.json':lock,'challenge.mjs':stamp('challenge.mjs')},stations:{},total:{}}
function simulate(samples,seed,stress){
 const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
 const scale=1+.12*random(),drift=.005*random()
 let bias=0
 return samples.map((_,j)=>{
   bias=.72*bias+.22*random()
   const u=samples[Math.max(0,j-(stress?3:0))].p[1]-samples[0].p[1]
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
   return e.bearing?{cancels:e.cancels,corrections:e.corrections,updates:e.bearing.updates}:{}
  }
  step({station,ms,base,delta}){
   const [a,b]=delta,j=ms/500
   const c=Math.cos(-.12),s=Math.sin(-.12)
   const sensorMs=stress&&j%73>=71?null:ms
   const stage=this.estimator.surface,before=stage.point.slice()
   const r=this.estimator.step({station,ms,sensorMs,xy:sensorMs===null?[NaN,NaN]:[base[0],base[1]],
    delta:sensorMs===null?[NaN,NaN]:stress?[a*c-b*s,a*s+b*c]:[a,b],
    pressure:sensorMs===null?null:pressure?.[j],pressureMs:sensorMs})
   if(sensorMs===null)assert.equal(r.status,'missing')
   if(sensorMs===null||Math.hypot(...delta)<.04)assert.deepEqual(stage.point,before)
   return r
  }
 }
}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
function score(env,t,seed,Type){
 let active
 class Watch extends Type{constructor(...args){super(...args);active=this}}
 const metrics={hiddenLevel:0,both:0,visible:0,visibleLevel:0,missing:0,level_pending:0,unresolved:0,blocked:0,passBoth:0,diverged:0,recovered:0,within10s:0,unpaid:0,paid:0,other:0,transfer:0}
 const changes=t.turns.map(i=>({i,first:0}))
 Object.assign(metrics,{turns:changes.length,after:0,after3:0,after5:0,afterMissing:0,afterWrong:0,afterZone:0,turnRecovered:0,turnDelay:0})
 let bad=0
 const data=replay(env,t,seed,.36,0,Watch,(j,r,s,q)=>{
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
 return {...data,...metrics,repairs:active.repairs,longRepairs:active.longRepairs,alerts:active.alerts,...active.extra}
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
 const choices=[]
 for(let end=28;end<ids.length-12;end+=4){
  const first=end-24
  const a=m.xyz(ids[first]),b=m.xyz(ids[end])
  if(Math.abs(Math.hypot(a[0]-b[0],a[2]-b[2])-24*m.pitch)>1e-6)continue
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
 const end=choices.sort((a,b)=>Math.abs(a-ids.length/2)-Math.abs(b-ids.length/2))[0]
 const loop=[...ids.slice(end-24,end).reverse(),...ids.slice(end-23,end+1)]
 assert.equal(loop.length,48)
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
  if(j>end&&j<=end+48)assert.deepEqual([w.paid,!!w.transferred],entry)
  if(j%4===0||j===walk.length-1){
    const q={i,p,f:label(app,m,i),bank:w.paid,change:!!w.transferred}
    if(j<=end||j>end+48)assert.deepEqual(q,t.samples[samples.length-(j>end?12:0)])
    samples.push(q)
  }
 }
 assert.equal(paid,1);assert.equal(w.i,n.goal);assert.equal(w.paid,n.bank)
 return {samples,turns:[end/4+1,end/4+7]}
}

function gaps(t){
 const samples=[],turns=[]
 for(let j=0;j<t.samples.length;j++){
   if(t.turns?.includes(j))turns.push(samples.length)
   samples.push(t.samples[j])
   if(j&&j%47===0)samples.push(t.samples[j],t.samples[j])
 }
 return {samples,turns}
}

const app=await source(process.argv[2])
try{
 assert.equal(version(app),files.engine)
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 let count=0
 for(const st of app.locations.filter(s=>prior.stations[s.id])){
  const {map,digest}=layers(app,st)
  assert.equal(digest,files.rows.find(row=>row.id===st.id).digest)
  const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
  const env={app,map,Nav},entry=report.stations[st.id]={}
  const chosen=fresh(env,routes)
  if(!chosen)continue
  const {route,t}=chosen,seed=parseInt(hash(route.id+'-turn-guard-26').slice(0,8),16)
  for(const [name,journey] of [['direct',t],['turn',reversal(env,route,t)]]){
   if(!journey)continue
   const u=gaps(journey),pressure=simulate(u.samples,seed^0x6c8324c1,true)
   for(const [key,C] of [['safe',SafeHeight],['forecast',Forecast]]){
     const v=score(env,u,seed,receiver(pressure,true,C)),k=name+'_'+key
     entry[k]=v;sum(report.total[k]??={},v)
   }
   for(const column of ['ticks','missing','after','afterMissing','turns']){
     assert.equal(entry[name+'_safe'][column],entry[name+'_forecast'][column])
   }
  }
  if(++count%20===0)console.log(count)
 }
 assert.equal(Object.keys(report.stations).length,100)
 for(const [k,v] of Object.entries(report.total))console.log(k,v.trips,v.joint3,v.joint5,v.ticks,'end',v.end,'wrong',v.wrong,'zone',v.zone,'after',v.after5,v.after)
 const dest=path('challenge.json')
 if(process.argv.includes('--write')&&!existsSync(dest))writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(dest))
}finally{await app.close()}
