import {gap,cellSurface,MapDisplay,levelCode} from '../station_system/tracking.mjs'
import {json} from '../station_system/source.mjs'
import {fileURLToPath} from 'node:url'
const model=json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url)))
export const name=([x,z])=>x?(x>0?'+X':'-X'):z>0?'+Z':'-Z'

// Separate positive control. Inputs are synthesized along real, adjacent route cells.
// The original four fixed probes are never changed or replaced.
export function aligned(app,s,path){
  const unit=cellSurface(app,s,path[0]),tracker=new MapDisplay(model,unit,0)
  const start=[...unit.point],level=levelCode(unit.floor)
  let prev=start
  for(let i=0;i<Math.min(25,path.length);i++){
    const [x,y,z]=s.xyz(path[i])
    if(gap(prev,[x,y,z])>s.pitch*1.01)break
    const t=i*500
    tracker.step({station:unit.id,ms:t,sensorMs:i===20?null:t,
      base:[x,z,i===18?level+99:level],reference:level,
      delta:[x-prev[0],z-prev[2]],grid:i%2?null:{tick:i,candidates:[[x+.6,z,.73],[x-4,z,.18]]}})
    prev=[x,y,z]
    if(gap(start,unit.point)>.1)return true
  }
  return false
}

export function traverse(nav,path){
  let w=nav.begin,crossings=0,rides=0
  const map=nav.surface
  if(path.length<2||nav.bank<0)return {status:'no_plan',rides}
  for(const id of path.slice(1)){
    if(w.arrived)break
    const last=w
    const lift=nav.activeLift(w)
    if(lift&&id===lift.lower&&w.i===lift.upper){
      if(!nav.canRide(w))return {status:'lift_blocked',rides}
      w=nav.board(w)
      for(let k=0;k<500&&w.ride;k++)w=nav.rideTick(w,.05)
      if(w.ride||w.i!==id)return {status:'lift_interrupted',rides}
      rides++
    }else{
      const [x,,z]=map.xyz(id)
      const dx=x-w.point[0],dz=z-w.point[2],metres=Math.hypot(dx,dz)
      if(metres>map.pitch*1.01)return {status:'gap',rides}
      w=nav.advance(w,dx,dz,metres)
      if(w.i!==id)return {status:'walking_blocked',rides}
    }
    if(last.paid<0&&w.paid>=0)crossings++
    if(last.paid>=0&&w.paid<0)return {status:'returned',rides}
  }
  const pass=crossings===1&&w.arrived&&nav.route.gates.includes(w.paid)
  return {status:pass?'arrived':'not_boarded',rides}
}

export function routeChecks(app,map,Navigator,routes,start){
  const totals={menus:0,arrived:0,normal:0,elevator:0,rides:0,controls:{}}
  const starts=new Set()
  for(const r of routes){
    const q=map.data.routes[r.id]
    if(!q?.start||map.nearest(q.start)!==start)continue
    totals.menus++
    totals[r.boarding.mode]++
    try{
      const nav=new Navigator(map,q),path=nav.routeFrom(nav.begin,30000)
      if(path.length>1){
        const p=map.xyz(path[1]),o=map.xyz(path[0])
        const dir=name([p[0]-o[0],p[2]-o[2]])
        if(!starts.has(dir)){
          starts.add(dir)
          totals.controls[dir]=aligned(app,map,path)
        }
      }
      const {status,rides}=traverse(nav,path)
      totals[status]=(totals[status]??0)+1
      totals.rides+=rides
    }catch{totals.error=(totals.error??0)+1}
  }
  return totals
}
