import {tracker} from '../core_landing/model.mjs'
import {norm,vector,dot,turn} from '../surface.mjs'

export function aligned(v,ride,prior,pitch){
  if(!(v.d>0)||!ride||ride.t<=0||ride.t>=1)return
  const axis=vector(ride.a,ride.b),run=norm(axis)
  if(run<.15)return
  const d=[v.dx,v.dz],prod=dot(d,axis)
  const angle=Math.atan2(Math.abs(turn(d,axis)),Math.abs(prod))
  if(angle>2*prior.angle_rad||!prod)return
  const remain=(prod>0?1-ride.t:ride.t)*run
  const excess=Math.max(0,v.d-remain)
  if(excess>pitch||remain<1e-8)return
  if(angle<1e-8&&!excess)return
  const length=Math.min(v.d,remain)
  const k=length*Math.sign(prod)/run
  const extra=.5*((angle/prior.angle_rad)**2+(excess/Math.hypot(pitch/2,v.d*prior.speed_log))**2)
  return {...v,dx:k*axis[0],dz:k*axis[1],d:length,cost:v.cost+extra}
}

export function pair(input,axis=false){
  const g=input.grid
  let stay=false,entered=false
  const grid={...g,walk:(w,x,z,d)=>{
    const q=g.walk(w,x,z,d,stay)
    if(!stay&&g.progress(w.i)==null&&g.progress(q.i)!=null)entered=true
    return q
  }}
  const f=tracker({...input,grid},true)
  const move=f.t.move
  f.t.move=function(p,v,h,add){
    const old=stay,seen=entered
    stay=entered=false
    try{
      move.call(this,p,v,h,add)
      if(entered&&g.progress(p.w.i)==null){
        stay=true
        move.call(this,p,v,h,add)
      }else if(axis){
        const along=aligned(v,g.flight(p.w.i),this.prior,g.pitch)
        if(along)move.call(this,p,along,h,add)
      }
    }finally{stay=old;entered=seen}
  }
  return f
}
export const projected=input=>pair(input,true)
