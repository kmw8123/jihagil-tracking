import {HeadingWalk} from '../deck_tracking/live.mjs'
// Restrict accidental entry into an irreversible edge. Already onboard
// travel keeps the original map direction and all collision rules.
export function approach(m,dx,dz){
 const speed=Math.hypot(dx,dz)
 const a=Object.create(m)
 a.step=(i,x,z)=>{
   const j=m.step(i,x,z)
   if(j<0||!x&&!z||x&&z||m.step(j,-x,-z)===i)return j
   const lane=x?(x>0?1:0):(z>0?3:2)
   if(m.wrongWay?.[4*i+lane])return j
   if(speed<.04||dx*x+dz*z<.45*speed)return -1
   return j
 }
 return a
}
export class EntryWalk extends HeadingWalk{
 integrate(delta,x,z){
   this.velocity=delta
   super.integrate(delta,x,z)
 }
 plan(f,budget){
   const m=this.map
   this.map=approach(m,...this.velocity)
   // Never retain a queued move across a freshly conflicting edge.
   let i=this.cell
   for(const j of this.trail.slice(0,budget)){
     if(this.map.step(i,m.cells[4*j]-m.cells[4*i],m.cells[4*j+1]-m.cells[4*i+1])!==j){this.trail=[];break}
     i=j
   }
   try{return super.plan(f,budget)}
   finally{this.map=m}
 }
}
