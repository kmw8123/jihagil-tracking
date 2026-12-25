// Causal research adapter. All physical moves still execute SafeHeight's
// directed, registered, collision-checked walk with its original speed cap.
import {SafeHeight} from '../surface_height/safe.mjs'

const clamp=(x,limit)=>Math.max(-limit,Math.min(limit,x))

// Fit only the rotation: PDR speed and absolute horizontal uncertainty may
// differ. Each observation is at the end of its increment, never the start.
export class Bearing {
 samples=[]
 bias=0
 updates=0
 reset(){this.samples=[]}
 observe([a,b],x,z){
  const q=this.samples
  q.push({a,b,x,z})
  if(q.length>21)q.shift()
  if(q.length<9)return
  let u=0,v=0,d=0
  for(let i=1;i<q.length;i++){
    u+=q[i].a;v+=q[i].b;d+=Math.hypot(q[i].a,q[i].b)
  }
  const width=Math.hypot(u,v),dx=x-q[0].x,dz=z-q[0].z,r=Math.hypot(dx,dz)
  if(width<4||width<.7*d||Math.abs(r-width)>.27*width)return
  const phi=Math.atan2(u*dz-v*dx,u*dx+v*dz)
  if(Math.abs(phi)>.45)return
  this.bias=clamp(this.bias+.07*clamp(phi-this.bias,.20),.30)
  this.updates++
 }
 correct([u,v]){
  const a=Math.cos(this.bias),b=Math.sin(this.bias)
  return [a*u-b*v,b*u+a*v]
 }
}

export function turning(prev,now){
 if(!prev)return false
 const a=Math.hypot(...prev),b=Math.hypot(...now)
 return a>.1&&b>.1&&prev[0]*now[0]+prev[1]*now[1]<.5*a*b
}

export class TurnGuard extends SafeHeight {
 bearing=new Bearing()
 lastMove=null
 holes=0
 cancels=0
 corrections=0
 resetEvidence(){
  super.resetEvidence()
  this.lastMove=null
  this.bearing.reset()
 }
 step(frame){
  const r=super.step(frame)
  if(r.status==='missing')this.holes++
  return r
 }
 align(delta){return delta}
 reacquire(){}
 integrate(delta,x,z){
  if(turning(this.lastMove,delta)&&(this.rescue.length||this.trail.length)){
    this.rescue=[];this.trail=[]
    this.cooldown=0;this.after=0
    this.cancels++
  }
  this.lastMove=Array.from(delta)
  const move=this.align(delta,x,z)
  if(this.holes>0)this.reacquire(move,x,z)
  this.holes=0
  super.integrate(move,x,z)
 }
}
export class Reacquire extends TurnGuard {
 reacquire([a,b],x,z){
   // Speed budget still computed from the fresh increment in the caller.
   const u=x-this.xy[0]-a,v=z-this.xy[1]-b,r=Math.hypot(u,v)
   if(r<.45)return
   const k=Math.min(.72,Math.min(1.5,.55*this.holes)/r)
   this.xy=[this.xy[0]+k*u,this.xy[1]+k*v]
   this.corrections++
 }
}
function adjusted(track,delta,x,z){
 track.bearing.observe(delta,x,z)
 return track.bearing.correct(delta)
}
export class Calibrated extends TurnGuard {
 align(d,x,z){return adjusted(this,d,x,z)}
}
export class Guarded extends Reacquire {
 align(d,x,z){return adjusted(this,d,x,z)}
}
