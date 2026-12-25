// Camera-free research adapter. Only the start cell is initialised externally.
import {HeadingWalk} from '../deck_tracking/live.mjs'
import {approach} from '../entry_motion/entry.mjs'
import {registered} from '../tread_link/live.mjs'
import {gap,levelCode} from '../station_system/tracking.mjs'
import {RelativePressure} from '../pressure_direction/live.mjs'
const sx=[1,-1,0,0],sz=[0,0,1,-1]
function push(q,x){
 let k=q.length
 while(k>0){
  const a=(k-1)>>1
  if(q[a].cost<=x.cost)break
  q[k]=q[a];k=a
 }
 q[k]=x
}
function pop(q){
 const first=q[0],last=q.pop()
 if(q.length){
  let k=0
  while(2*k+1<q.length){
   let a=2*k+1
   if(a+1<q.length&&q[a].cost>q[a+1].cost)a++
   if(q[a].cost>=last.cost)break
   q[k]=q[a];k=a
  }
  q[k]=last
 }
 return first
}
// No reference label filter. A branch must connect back to the current
// pose by allowed edges. A pressure reading alone never advances a step.
export function trace(m,start,xy,h,recover){
 const p=m.pitch,c=m.cells
 const d=i=>Math.hypot(c[4*i]*p-xy[0],c[4*i+1]*p-xy[1])
 const dz=i=>h===null?0:Math.abs(c[4*i+2]/1000-h)
 const range=d(start)
 if(range>24||!recover&&range>7)return []
 const limit=recover?Math.ceil((range+23)/p):Math.min(Math.floor(5/p),Math.ceil((range+1.25)/p))
 const seen=new Map([[start,0]])
 const q=[{i:start,depth:0,parent:null,cost:0}]
 let best=null,cost=Infinity,work=0,head=0
 while((recover?q.length:head<q.length)&&work++<6500){
   const node=recover?pop(q):q[head++]
   const {i,depth}=node
   if(depth>seen.get(i))continue
   const residual=d(i),err=dz(i)
   const u=residual+1.0*Math.max(0,err-.70)+depth*p*(recover?.025:.045)
   if(u<cost){best=node;cost=u}
   if(recover&&residual<.2&&err<.45)break
   if(!recover&&(cost<.115||depth*p>range+.65&&cost<.43))break
   if(depth>=limit)continue
   for(let k=0;k<4;k++){
    const j=m.step(i,sx[k],sz[k])
    if(j<0||seen.get(j)<=depth+1||m.blockers.has(j)||!registered(m,i,j))continue
    if(m.manualRun?.[j]&&!m.manualRun[i])continue
    seen.set(j,depth+1)
    const next={i:j,depth:depth+1,parent:node,cost:0}
    if(recover){
     next.cost=(depth+1)*p+1.12*d(j)+dz(j)
     push(q,next)
    }else q.push(next)
   }
 }
 const out=[]
 for(let node=best;node?.parent;node=node.parent)out.push(node.i)
 return out.reverse()
}
export class OffsetHeight extends HeadingWalk{
 constructor(weights,surface,ms,app,map,forest=null){
   super(weights,surface,ms,app,map)
   this.pressure=new RelativePressure(forest,surface.point[1],ms)
   this.cooldown=0
   this.alerts=0
   this.zero=0;this.flat=[]
 }
 // Strict horizontal interface. A third input component would leak labels.
 step({station,ms,sensorMs,xy,delta,pressureMs=null,pressure=null}){
   if(!Array.isArray(xy)||xy.length!==2)throw Error('horizontal observation required')
   const old=this.surface.point
   const f=levelCode(this.surface.floor)
   const tick=this.index
   const obs=this.pressure.step(ms,pressureMs,pressure)
   // Estimate slow pressure offset only after a stable, tracked flat.
   if(!obs||sensorMs===null)this.flat=[]
   if(obs&&sensorMs!==null){
     const a=this.flat
     a.push({y:obs.y,p:old[1],e:Math.hypot(old[0]-this.xy[0],old[2]-this.xy[1])})
     if(a.length>9)a.shift()
     if(a.length===9&&a.every(v=>v.e<.65&&Math.abs(v.p-old[1])<.08&&Math.abs(v.y-obs.y)<.55)){
       const err=a.reduce((s,v)=>s+v.y-v.p,0)/a.length-this.zero
       if(Math.abs(err)<1.6)this.zero+=Math.min(.045,Math.max(-.045,.12*err))
     }
   }
   this.altitude=obs?obs.y-this.zero+.36*obs.trend:null
   if(obs?.trend)this.alerts++
   const r=super.step({station,ms,sensorMs,base:[...xy,f],delta,reference:f,
    grid:tick%2?null:{tick,candidates:[]}})
   if(r.status!=='level_pending')return r
   // The estimate has legitimately moved to another level. The old level
   // only initialised the horizontal network. It is not a sensor reading.
   const s=this.surface,residual=Math.hypot(s.point[0]-xy[0],s.point[2]-xy[1])
   const stuck=Math.hypot(...delta)>=.04&&gap(s.point,old)<.001&&residual>.35
   return {...r,point:[...s.point],floor:s.floor,paid:s.paid,residual,
    status:residual>5?'unresolved':stuck?'blocked':'mapped'}
 }
 integrate(delta,x,z){
  this.velocity=delta
  super.integrate(delta,x,z)
 }
 plan(_,budget){
  const m=this.map,p=this.surface.point,h=this.altitude
  const range=Math.hypot(p[0]-this.xy[0],p[2]-this.xy[1])
  const disagreement=range>1.65||h!==null&&Math.abs(h-p[1])>1.55
  this.conflict=disagreement?this.conflict+1:0
  if(this.trail.length){
   const target=m.xyz(this.trail.at(-1))
   if(Math.hypot(target[0]-this.xy[0],target[2]-this.xy[1])>4)this.trail=[]
  }
  if(!this.trail.length&&this.conflict>=2&&this.index>=this.cooldown){
   const path=trace(m,this.cell,this.xy,h,true)
   this.cooldown=this.index+4
   if(path.length){this.trail=path;this.repairs++}
  }
  if(this.trail.length)return this.trail.splice(0,budget)
  return trace(range>1.65?m:approach(m,...this.velocity),this.cell,this.xy,h,false).slice(0,budget)
 }
}
