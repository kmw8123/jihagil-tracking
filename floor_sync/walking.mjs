// Observed steps only. A nearby connection supports a hypothesis but never
// chooses a turn on behalf of the walker, opens a door or labels the surface.
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs'
import {AlignedMapLift} from '../lift_map/aligned.mjs'
import {MapLift} from '../lift_map/adapter.mjs'

function reserved(session,s,ms){
  if(!session)return false
  if(session instanceof AlignedMapLift&&session.held)return true
  const a=session instanceof AlignedMapLift?session.base:session
  if(!(a instanceof MapLift))return true
  const b=a.bridge
  return !!(a.armed||a.confirmed||b.armed||b.confirmed||ms-b.lastArrival<3000||
    b.links.some(l=>l.id===s.id&&l.from.floor===s.floor&&l.paid===s.paid&&gap(s.point,l.from.point)<=1.2))
}

function pose(map,s){
  const i=map.nearest(s.point,.24)
  if(i<0||gap(s.point,map.xyz(i))>map.pitch*.72||Math.abs(s.point[1]-map.xyz(i)[1])>.001)return null
  return {i,point:s.point,paid:s.bank,transferred:s.transferred,arrived:false}
}
function compatible(s,p){
  return p.paid===s.bank&&!!p.transferred===!!s.transferred
}

// Small, directed search limited to the two currently plausible labels.
// No route, destination, navigation progress or elevator edge in this graph.
export function corridor(app,map,s,level,dx,dz){
  const from=levelCode(s.floor),w=pose(map,s)
  const step=Math.hypot(dx,dz)
  if(!w||!Number.isFinite(from)||!Number.isInteger(level)||from===level||!(step>.035&&step<=1.50001))return false
  const code=q=>levelCode(app.stationFloorLabel(s.id,map.floor(q.i),q.point[1],q.point[2]))
  if(code(w)!==from)return false
  const end=map.walk(w,dx,dz,step)
  if(!compatible(s,end)||gap(end.point,[s.point[0]+dx,0,s.point[2]+dz])>.16)return false
  const n=Math.ceil(step/(map.pitch*.32))
  let probe=w,seen=false
  for(let i=0;i<n;i++){
    const next=map.walk(probe,dx,dz,step/n)
    const f=code(next)
    if(!compatible(s,next)||Math.abs(next.point[1]-probe.point[1])>.28501||
       (f!==level&&(f!==from||seen)))return false
    probe=next
    if(f===level)seen=true
  }
  if(probe.i!==end.i)return false
  if(seen)return true
  // Require a reachable change ahead. A geometrically close point on the
  // other side of a wall or down a one-way escalator cannot count.
  const queue=[[end,0]],visited=new Set([end.i])
  const maxSteps=Math.floor(3.2/map.pitch)
  for(let k=0;k<queue.length;k++){
    const [p,steps]=queue[k]
    if(steps>=maxSteps)continue
    for(const [u,v] of [[1,0],[-1,0],[0,1],[0,-1]]){
      const i=map.step(p.i,u,v)
      if(i<0||visited.has(i))continue
      const [x,y,z]=map.xyz(i)
      const forward=((x-s.point[0])*dx+(z-s.point[2])*dz)/step
      if(forward<-.05||Math.abs(y-p.point[1])>.28501)continue
      const a=x-p.point[0],b=z-p.point[2]
      const q=map.walk(p,a,b,Math.hypot(a,b))
      if(q.i!==i||!compatible(s,q))continue
      visited.add(i)
      const f=code(q)
      if(f===level&&forward>=.1)return true
      if(f===from)queue.push([q,steps+1])
    }
  }
  return false
}

export class WalkingSync extends MapDisplay{
  constructor(weights,surface,startedMs,app,map,liftSession=null){
    super(weights,surface,startedMs,liftSession)
    this.app=app;this.map=map
    this.pending=null
  }
  step(input){
    const s=this.surface,origin=s.point,prior=levelCode(s.floor),prev=this.pending
    this.pending=null
    const fresh=input.sensorMs!==null&&input.sensorMs>this.lastSensor
    const result=super.step(input)
    if(result.status!=='level_pending'||this.surface!==s||!fresh||this.confirmed!==prior||
      gap(origin,s.point)>.00001||!input.delta?.every(Number.isFinite)||reserved(this.liftSession,s,input.ms))return result
    const [x,z,level]=input.base
    if(!Number.isInteger(level)||level!==input.reference||level===prior)return result
    const [u,v]=input.delta,speed=Math.hypot(u,v)
    const dx=x-origin[0],dz=z-origin[2],d=Math.hypot(dx,dz)
    const count=prev&&prev.level===level?prev.count+1:1
    this.pending={count,level}
    if(!(speed>=.04&&speed<=1.5&&d>.04&&d<=4.5)||count>10)return result
    // When just one floor observation has arrived, both measurements of
    // horizontal motion must agree. Confirmation is deferred to a later tick.
    if(count===1&&Math.hypot(dx-u,dz-v)>.25)return result
    if(dx*u+dz*v<.3*speed*d)return result
    const a=Math.min(1,1.5/d,2.25*speed/d)
    if(!corridor(this.app,this.map,s,level,dx*a,dz*a))return result
    s.move(dx*a,dz*a)
    if(gap(origin,s.point)>1.50001)throw Error('Step budget exceeded')
    return {...result,approach:true}
  }
}
