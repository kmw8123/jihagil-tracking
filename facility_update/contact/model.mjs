import {terrain} from '../terrain/model.mjs'
import {Direction,Verify} from '../exit_confirm/model.mjs'

export function project(grid,start,v){
  if(v.d<1e-8)return {w:start,loss:0}
  const count=Math.ceil(v.d/grid.pitch)
  const dx=v.dx/count,dz=v.dz/count
  let w=start,crossings=0,loss=0
  for(let j=0;j<count;j++){
    const q=grid.walk(w,dx,dz,v.d/count)
    if(grid.manualRun?.[q.i]||Math.abs(q.point[1]-w.point[1])>.30)return null
    const x=q.point[0]-w.point[0],z=q.point[2]-w.point[2]
    const error=Math.hypot(x-dx,z-dz)
    if(error>.001)loss+=error
    if((w.paid>=0)!==(q.paid>=0)&&++crossings>1)return null
    w=q
  }
  if(loss>0){
    if(crossings||grid.level(start.i)!==grid.level(w.i)||!!start.transferred!==!!w.transferred)return null
    const dot=(w.point[0]-start.point[0])*v.dx+(w.point[2]-start.point[2])*v.dz
    if(dot<.25*v.d*v.d||loss>Math.max(grid.pitch,.75*v.d))return null
  }
  return {w,loss}
}
export function contact(grid){
  const T=terrain(grid)
  return class Contact extends T{
    move(p,v,h,add){
      const step=project(grid,p.w,v)
      if(!step)return
      const {loss,w}=step
      const drag=(p.drag??0)*.8+loss
      if(drag>4*grid.pitch)return
      const sigma=Math.hypot(grid.pitch/2,v.d*this.prior.angle_rad)
      const penalty=.5*(loss/sigma)**2
      super.move({...p,drag,cost:p.cost+penalty},v,h,q=>{
        if(loss>0){
          q.length=Math.max(0,q.length-loss)
          q.touched=(p.touched??0)+1
        }
        add(q)
      },w)
    }
  }
}
export function replay({map,grid,origin,prior,probe,observations}){
  const T=contact(grid)
  const t=new T(map,origin,prior,probe)
  const course=new Direction(prior),verify=new Verify(origin,prior)
  let empty=0,touched=0
  const path=observations.map(({delta,ms,pressure})=>{
    const s={delta:course.update(delta),ms,pressure}
    const r=t.step(s)
    if(!t.beam.length)empty=1
    if(t.beam[0]?.touched)touched=1
    return verify.step(r,s)
  })
  return {path,stats:{empty,touched}}
}
