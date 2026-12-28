import {tracker as priorTracker} from '../core_landing/model.mjs'

export function finish(animate,ride,dt,input,frame,length){
  if(frame.done||frame.t<=ride.t||(1-frame.t)*length>.02)return frame
  const target=ride.s.points.at(-1)
  const gap=p=>Math.hypot(...p.map((x,i)=>x-target[i]))
  if(gap(frame.p)>.02)return frame
  const end=animate(ride,dt+.020001/3,input)
  return end.done&&gap(end.p)<1e-8?end:frame
}

export function flat(input,raw=true){
  const g=input.grid
  let stay=false
  const grid={...g,walk:(w,x,z,d)=>g.walk(w,x,z,d,stay)}
  const f=priorTracker({...input,grid},raw)
  const move=f.t.move
  f.t.move=function(p,v,h,add){
    const old=stay
    stay=Math.abs(p.w.point[1]-h)<=.15
    try{return move.call(this,p,v,h,add)}finally{stay=old}
  }
  return f
}
