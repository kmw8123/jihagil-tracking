import {registered} from '../tread_link/live.mjs'
import {OffsetHeight} from './offset.mjs'
import {levelCode} from '../station_system/tracking.mjs'
// Check all clocks before the pressure state is touched. Bad messages with
// a wrong clock/station can be retried, whereas real gaps consume a tick.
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
function reconnect(m,start,xy,h){
 const p=m.pitch,c=m.cells
 const d=i=>Math.hypot(c[4*i]*p-xy[0],c[4*i+1]*p-xy[1])
 const dz=i=>h===null?0:Math.abs(c[4*i+2]/1000-h)
 const range=d(start)
 if(range>48)return []
 const limit=Math.ceil((range+52)/p)
 const seen=new Map([[start,0]])
 const q=[{i:start,depth:0,parent:null,cost:0}]
 let best=null,cost=Infinity,work=0
 while(q.length&&work++<25000){
   const node=pop(q)
   const {i,depth}=node
   if(depth>seen.get(i))continue
   const residual=d(i),err=dz(i)
   const u=residual+1.0*Math.max(0,err-.70)+depth*p*.025
   if(u<cost){best=node;cost=u}
   if(residual<.2&&err<.45)break
   if(depth>=limit)continue
   for(let k=0;k<4;k++){
    const j=m.step(i,sx[k],sz[k])
    if(j<0||seen.get(j)<=depth+1||m.blockers.has(j)||!registered(m,i,j))continue
    if(m.manualRun?.[j]&&!m.manualRun[i])continue
    seen.set(j,depth+1)
    const next={i:j,depth:depth+1,parent:node,cost:0}
    next.cost=(depth+1)*p+1.12*d(j)+dz(j)
    push(q,next)
   }
 }
 if(!best||d(best.i)>1.35||dz(best.i)>2.75)return []
 const out=[]
 for(let node=best;node?.parent;node=node.parent)out.push(node.i)
 return out.reverse()
}
export class SafeHeight extends OffsetHeight{
 rescue=[];after=0;longRepairs=0;unknown=false
 resetEvidence(){super.resetEvidence();this.rescue=[]}
 plan(f,budget){
   const m=this.map,p=this.surface.point
   const distance=Math.hypot(p[0]-this.xy[0],p[2]-this.xy[1])
   if(distance<1.3)this.rescue=[]
   let steps=this.rescue.length?this.rescue.splice(0,budget):super.plan(f,budget)
   if(!steps.length&&distance>2&&this.conflict>=2&&this.index>=this.after){
      this.after=this.index+8
      this.rescue=reconnect(m,this.cell,this.xy,this.altitude)
      if(this.rescue.length){
       this.longRepairs++
       this.trail=[]
       steps=this.rescue.splice(0,budget)
      }
   }
   for(const i of steps){
     const v=m.xyz(i)
     const code=levelCode(this.app.stationFloorLabel(m.data.station,m.floor(i),v[1],v[2]))
     if(!Number.isInteger(code)){
       this.unknown=true;this.resetEvidence()
       return []
     }
   }
   return steps
 }
 step({station,ms,sensorMs,xy,delta,pressureMs=null,pressure=null}){
   if(station!==this.surface.id||!Number.isSafeInteger(ms)||ms!==this.started+500*this.index||
       sensorMs!==null&&(!Number.isSafeInteger(sensorMs)||sensorMs<0||sensorMs<this.last||sensorMs>ms)||
       pressureMs!==null&&(!Number.isSafeInteger(pressureMs)||pressureMs<0||pressureMs>ms)||
       !Array.isArray(xy)||xy.length!==2)throw new RangeError('Invalid station, timestamp or input shape')
   const ok=sensorMs!==null&&sensorMs>=this.started&&sensorMs>this.last&&ms-sensorMs<=500&&
      xy.every(Number.isFinite)&&delta?.length===2&&delta.every(Number.isFinite)&&Math.hypot(...delta)<=1.50001&&
      Number.isInteger(levelCode(this.surface.floor))
   this.unknown=false
   const r=super.step({station,ms,sensorMs:ok?sensorMs:null,xy,delta:ok?delta:[0,0],
      pressureMs:ok?pressureMs:null,pressure:ok?pressure:null})
   if(sensorMs!==null)this.last=sensorMs
   if(this.unknown||!Number.isInteger(levelCode(this.surface.floor)))
     return {station,ms,sensorMs,status:'level_pending',fieldVerified:false}
   return r
 }
}
