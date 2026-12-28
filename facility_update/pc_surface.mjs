import {distance} from './surface.mjs'

// Use the same movement engine as the live map. No destination field or
// route search is available to this adapter. The paid flag, not a transfer
// entitlement, is all that a test start contributes.
export function pcProbe(app,map){
  const level=i=>{
    const p=map.xyz(i)
    return app.stationFloorLabel(map.data.station,map.floor(i),p[1],p[2])
  }
  return (start,path)=>{
    if(typeof start.paid!=='boolean'||!start.floor)return null
    const i=map.nearest(start.point,.34)
    if(i<0||level(i)!==start.floor||start.paid&&!map.data.gates.length)return null
    const origin=map.xyz(i)
    if(distance(origin,start.point)>map.pitch*.75)return null
    let w={point:origin,i,paid:start.paid?0:-1,arrived:false}
    const points=[]
    let count=0
    for(const p of path){
      const before=w.paid,dx=p[0]-w.point[0],dz=p[2]-w.point[2]
      const n=Math.ceil(Math.hypot(dx,dz)/.25)
      if(n>400)return null
      for(let k=n;k>0;k--){
        const x=(p[0]-w.point[0])/k,z=(p[2]-w.point[2])/k
        const m=map.walk(w,x,z,Math.hypot(x,z))
        if(m.transferred||Math.abs(m.point[1]-w.point[1])>.2||
           Math.hypot(m.point[0]-w.point[0]-x,m.point[2]-w.point[2]-z)>.025)return null
        if((m.paid>=0)!==(w.paid>=0))count++
        w=m
      }
      if(level(w.i)!==start.floor||distance(w.point,p)>.025||Math.abs(w.point[1]-origin[1])>.3)return null
      points.push(w.point.slice())
    }
    return {point:w.point.slice(),points,crossings:count,paid:w.paid>=0}
  }
}
