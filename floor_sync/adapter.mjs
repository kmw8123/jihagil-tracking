// Research-only adapter for cell maps. Never accepts navigation paths or destinations.
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs'

// Check the local connected approach, including the direction of escalators.
// A preview is discarded and cannot change the permanent cursor or pay a fare.
export function connected(app,map,s,level,dx,dz){
  const origin=s.point,from=levelCode(s.floor)
  const i=map.nearest(origin,.24)
  const len=Math.hypot(dx,dz)
  if(i<0||!Number.isFinite(from)||!Number.isInteger(level)||from===level||!(len>.05&&len<=1.50001))return false
  let w={point:origin,i,paid:s.bank,transferred:s.transferred,arrived:false}
  const code=u=>levelCode(app.stationFloorLabel(s.id,map.floor(u.i),u.point[1],u.point[2]))
  if(code(w)!==from||gap(origin,map.xyz(i))>map.pitch*.72||
    Math.abs(origin[1]-map.xyz(i)[1])>.001)return false
  const stride=Math.min(.095,map.pitch*.45)
  let k=0,found=false
  while(k<3.2){
    const step=k<len?Math.min(stride,len-k):stride
    const p=map.walk(w,dx,dz,step)
    k+=step
    if(p.paid!==s.bank||!!p.transferred!==!!s.transferred||
       gap(p.point,[origin[0]+k*dx/len,0,origin[2]+k*dz/len])>.10||
       Math.abs(p.point[1]-w.point[1])>.28501)return false
    const next=code(p)
    if(next!==level&&(next!==from||found))return false
    if(next===level)found=true
    if(found&&k>=len){
      // Check the precise movement that the actual app would receive.
      const q=map.walk({point:origin,i,paid:s.bank,transferred:s.transferred,arrived:false},dx,dz,len)
      return q.paid===s.bank&&!!q.transferred===!!s.transferred&&[from,level].includes(code(q))&&
        gap(q.point,[origin[0]+dx,0,origin[2]+dz])<.10
    }
    w=p
  }
  return false
}

export class FloorSync extends MapDisplay{
  constructor(weights,surface,startedMs,app,map,liftSession=null){
    super(weights,surface,startedMs,liftSession)
    this.app=app;this.map=map
    this.pending=null
  }
  step(input){
    const s=this.surface
    const start=s.point,prior=levelCode(s.floor)
    const prev=this.pending
    this.pending=null
    const result=super.step(input)
    // If the ordinary tracker moved or an elevator is in use do not spend a
    // second displacement budget. Recovery is only for a leading floor signal.
    if(result.status!=='level_pending'||this.surface!==s||this.liftSession||
       this.confirmed!==prior||gap(start,s.point)>.00001||!input.delta?.every(Number.isFinite))return result
    const [x,z,level]=input.base
    if(level!==input.reference||!Number.isInteger(level)||level===prior)return result
    const [u,v]=input.delta,speed=Math.hypot(u,v)
    const dx=x-start[0],dz=z-start[2],distance=Math.hypot(dx,dz)
    if(!(speed>=.06&&speed<=1.5&&distance>.06&&distance<=4.5)||
       dx*u+dz*v<.65*speed*distance)return result
    if(prev&&input.sensorMs<=prev.sensorMs)return result
    const count=prev&&prev.level===level?prev.count+1:1
    this.pending={level,count,sensorMs:input.sensorMs}
    if(count<2||count>10)return result
    const a=Math.min(1,1.5/distance,1.8*speed/distance)
    if(connected(this.app,this.map,s,level,dx*a,dz*a)){
      s.move(dx*a,dz*a)
      if(gap(start,s.point)>1.50001)throw Error('Step budget exceeded')
      // Do not publish on the probing tick. The next actual reading must agree.
      return {...result,approach:true}
    }
    return result
  }
}
