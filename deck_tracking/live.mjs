// Research-only observations, metres in the local map frame. No route access.
import {RegisteredWalk,registered,search} from '../tread_link/live.mjs'
import {levelCode,gap} from '../station_system/tracking.mjs'
const require=ok=>{if(!ok)throw RangeError('Invalid observation, edge or clock')}
const sx=[1,-1,0,0],sz=[0,0,1,-1]
const label=(app,m,i)=>levelCode(app.stationFloorLabel(m.data.station,m.floor(i),m.cells[i*4+2]/1000,m.cells[i*4+1]*m.pitch))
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
// Search for a reachable point on the observed level. An initial retreat
// can be essential at a split stair. Every step in the return value is a
// directed, collision-checked edge, including steps that increase residual.
export function detour(app,m,start,xy,level){
 const p=m.pitch,c=m.cells,initial=label(app,m,start)
 const distance=i=>Math.hypot(c[4*i]*p-xy[0],c[4*i+1]*p-xy[1])
 const range=distance(start)
 if(range>24||!Number.isInteger(initial)||!Number.isInteger(level))return []
 const limit=Math.ceil((range+23)/p)
 const seen=new Map([[start,0]])
 const q=[{i:start,depth:0,parent:null,cost:0}]
 let best=null,cost=Infinity,work=0
 while(q.length&&work++<6500){
  const node=pop(q)
  const {i,depth}=node
  if(depth>seen.get(i))continue
  const d=distance(i)
  if(label(app,m,i)===level&&d<=1.35&&d+.025*depth*p<cost){
   best=node;cost=d+.025*depth*p
   if(d<.22)break
  }
  if(depth>=limit||best&&depth>best.depth+12)continue
  for(let k=0;k<4;k++){
   const j=m.step(i,sx[k],sz[k])
   if(j<0||seen.get(j)<=depth+1||m.blockers.has(j)||!registered(m,i,j))continue
   if(m.manualRun?.[j]&&!m.manualRun[i])continue
   const f=label(app,m,j)
   if(f!==initial&&f!==level)continue
   seen.set(j,depth+1)
   push(q,{i:j,depth:depth+1,parent:node,cost:(depth+1)*p+1.12*distance(j)})
  }
 }
 const out=[]
 for(let node=best;node?.parent;node=node.parent)out.push(node.i)
 return out.reverse()
}
export class ReturnWalk extends RegisteredWalk{
 conflict=0;previous=null;trail=[];repairs=0
 integrate(delta,x,z){
   const u=this.xy[0]+delta[0],v=this.xy[1]+delta[1]
   const k=Math.min(.18,.26/Math.max(.01,Math.hypot(x-u,z-v)))
   this.xy=[u+(x-u)*k,v+(z-v)*k]
 }
 plan(f,budget){
   const s=this.surface,m=this.map
   const conflict=!s.accepts(f)||Math.hypot(s.point[0]-this.xy[0],s.point[2]-this.xy[1])>1.65
   if(this.previous!==f){this.conflict=0;this.trail=[]}
   this.previous=f
   this.conflict=conflict?this.conflict+1:0
   if(this.trail.length){
     const target=m.xyz(this.trail.at(-1))
     if(Math.hypot(target[0]-this.xy[0],target[2]-this.xy[1])>4)this.trail=[]
   }
   if(!this.trail.length&&this.conflict>=2){
     const path=detour(this.app,m,this.cell,this.xy,f)
     if(path.length){this.trail=path;this.repairs++}
   }
   if(this.trail.length)return this.trail.splice(0,budget)
   return search(this.app,m,this.cell,this.xy,f,budget)
 }
 resetEvidence(){this.trail=[];this.conflict=0}
 step({station,ms,sensorMs,base,reference,grid,delta}){
   const tick=this.index,s=this.surface,m=this.map
   require(station===s.id&&ms===this.started+500*tick&&Number.isSafeInteger(ms))
   require(sensorMs===null||(Number.isSafeInteger(sensorMs)&&sensorMs>=0&&sensorMs<=ms&&sensorMs>=this.last))
   const fresh=sensorMs!==null&&sensorMs>=this.started&&sensorMs>this.last&&ms-sensorMs<=500
   const ok=fresh&&base?.length===3&&base.every(Number.isFinite)&&Number.isInteger(reference)&&
     reference===base[2]&&delta?.length===2&&delta.every(Number.isFinite)&&Math.hypot(...delta)<=1.50001
   const r=this.model.step(ok?{tick,base,delta,reference,grid}:
    {tick,base:[NaN,NaN,NaN],delta:[NaN,NaN],reference:NaN,grid:tick%2?null:{tick,candidates:[]}})
   const out={station,ms,sensorMs,fieldVerified:false}
   this.index++
   if(sensorMs!==null)this.last=sensorMs
   if(!ok||!r.position.every(Number.isFinite)){this.resetEvidence();return {...out,status:'missing'}}
   const [x,z,f]=r.position,rate=Math.hypot(...delta),before=s.point
   if(rate>=.04){
     this.integrate(delta,x,z)
     const budget=Math.floor((Math.min(1.5,1.8*rate+.08)+1.e-6)/m.pitch)
     const plan=this.plan(f,budget)
     require(plan.length<=budget)
     for(const j of plan){
       const p=m.xyz(j)
       const dx=p[0]-s.point[0],dz=p[2]-s.point[2]
       require(Math.abs(Math.hypot(dx,dz)-m.pitch)<1e-5)
       require(m.step(this.cell,Math.round(dx/m.pitch),Math.round(dz/m.pitch))===j&&!m.blockers.has(j)&&
         registered(m,this.cell,j)&&(!m.manualRun?.[j]||m.manualRun[this.cell]))
       if(!s.move(dx,dz)){this.resetEvidence();break}
       require(gap(p,s.point)<1.e-5&&Math.abs(p[1]-s.point[1])<1.e-5)
       this.cell=j
     }
     require(gap(s.point,before)<=1.50001)
   }else this.resetEvidence()
   if(!s.accepts(f))return {...out,status:'level_pending'}
   const residual=Math.hypot(x-s.point[0],z-s.point[2])
   const stuck=rate>=.04&&gap(before,s.point)<.001&&residual>.35
   return {...out,status:residual>5?'unresolved':stuck?'blocked':'mapped',
     point:[...s.point],floor:s.floor,paid:s.paid,residual}
 }
}

// Eight-way prior is soft and causal. No use of labels or path tangents.
export class HeadingWalk extends ReturnWalk{
 angles=[]
 resetEvidence(){super.resetEvidence();this.angles=[]}
 integrate([a,b],x,z){
  const step=Math.PI/4,angle=Math.atan2(b,a),speed=Math.hypot(a,b)
  const diff=angle-this.lastAngle
  this.lastAngle=angle
  if(Math.cos(diff)<.84)this.angles=[]
  this.angles.push([a,b])
  if(this.angles.length>6)this.angles.shift()
  const [u,v,n]=this.angles.reduce(([i,j,k],[p,q])=>[i+p,j+q,k+Math.hypot(p,q)],[0,0,0])
  const avg=Math.atan2(v,u),target=step*Math.round(avg/step)
  if(this.angles.length<2||Math.hypot(u,v)<n*.97||Math.abs(avg-target)>.31)return super.integrate([a,b],x,z)
  const t=.76
  super.integrate([a*(1-t)+t*speed*Math.cos(target),b*(1-t)+t*speed*Math.sin(target)],x,z)
 }
}
