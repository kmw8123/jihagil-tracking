import {Guarded} from './live.mjs'
import {trace} from '../surface_height/offset.mjs'

// Offset extension is permitted only after a long, vertically and
// horizontally coherent landing far from the known initial elevation.
export class Plateau extends Guarded{
 plateauSteps=0
 adjust(){
  if(this.altitude===null||this.flat.length!==9)return
  const y=this.surface.point[1]
  if(Math.abs(y-this.pressure.origin)<7)return
  const r=this.flat
  if(!r.every(e=>e.e<.65&&Math.abs(e.p-y)<.08&&Math.abs(e.y-r.at(-1).y)<.55))return
  const err=r.reduce((sum,e)=>sum+e.y-e.p,0)/r.length-this.zero
  if(Math.abs(err)<1.6||Math.abs(err)>2.75)return
  const dh=Math.sign(err)*.045
  this.zero+=dh;this.altitude-=dh;this.plateauSteps++
 }
 plan(f,budget){
   this.adjust()
   return super.plan(f,budget)
 }
}

// Regression slope in metres per half-second. Reject isolated jumps and
// plateaus. Absence of support leaves the original observation unchanged.
export function slope(seq){
 if(seq.length<5||seq.some(x=>!Number.isFinite(x)||x<=0))return 0
 const y=seq.slice(-5).map(p=>-8434.5*Math.log(p/seq.at(-1)))
 const mean=y.reduce((a,b)=>a+b)/5
 const k=y.reduce((s,v,i)=>s+(i-2)*v,0)/10
 const ss=y.reduce((s,v)=>s+(v-mean)**2,0)
 if(Math.abs(k)<.12||10*k*k<.78*ss)return 0
 return Math.sign(k)*Math.min(.5,1.5*Math.abs(k))
}

export class Forecast extends Plateau{
 forecasts=0;proactive=0
 adjust(){
   super.adjust()
   if(this.altitude===null)return
   const dh=slope(this.pressure.seq)
   if(!dh)return
   this.altitude+=dh
   this.forecasts++
   const p=this.surface.point
   const err=this.altitude-p[1],r=this.flat
   // Seek an earlier correction only if observed climbing persists on a
   // recently flat surface. The full directed graph search still decides
   // if an alternate height can be reached on foot.
   if(this.trail.length||this.rescue.length||this.index<this.cooldown||
      r.length<5||Math.abs(err)<.82||err*dh<=0||
      !r.slice(-5).every(e=>Math.abs(e.p-p[1])<.08))return
   const plan=trace(this.map,this.cell,this.xy,this.altitude,true)
   if(!plan.length)return
   const target=this.map.xyz(plan.at(-1))
   if(Math.abs(target[1]-this.altitude)+.35>=Math.abs(err))return
   this.trail=plan
   this.repairs++;this.proactive++
   this.cooldown=this.index+4
 }
}
