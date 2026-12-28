import {distance} from '../surface.mjs'
import {strictMobile} from '../strict_probe.mjs'

export const paid=f=>f!==false&&f!=='outside'
const asBool=e=>({...e,paid:paid(e.paid)})
const unit=(x,z)=>[x/Math.hypot(x,z),z/Math.hypot(x,z)]
export function bankIndex(inventory){
  const banks=[...new Set(inventory.links.filter(l=>l.kind==='gate').map(l=>l.bankId))]
  return id=>banks.indexOf(id)
}

// The original app uses a continuous surface. i is a local interned pose,
// not a position read from the replay. Never convert a transfer to a gate.
export function bridge(world,origin,{finish,inspectRound,tolerance=1e-6}={}){
  const {c,cfg,api,inventory}=world
  const bank=bankIndex(inventory)
  const lanes=inventory.links.map(l=>l.kind==='gate'?{...l,bankId:l.id}:l)
  const native=strictMobile(cfg,{links:lanes})
  const links=inventory.links.filter(l=>l.kind!=='gate'||paid(l.from.paid)!==paid(l.to.paid))
    .map(l=>({...l,from:asBool(l.from),to:asBool(l.to),
      ...(l.kind==='gate'?{bankId:l.id,bankIndex:bank(l.bankId)}:{}),
      eligible:l.eligible&&!l.simulationOnly&&!l.observationOnly}))
  const map={...inventory,links,pinned:true,scene:true,frame:'mobile-engine-local'}
  const zone=(p,f,current)=>c.engine?current:c.stationFareZoneAt(f,p)
  function probe(start,path){
    const fare=zone(start.point,start.floor,start.paid)
    if(paid(fare)!==start.paid)return null
    const q=native({...start,paid:fare},path)
    if(!q||q.hits.some(h=>!links.some(l=>l.kind==='gate'&&l.bankId===h.bankId)))return null
    return {...q,paid:paid(q.paid)}
  }
  const pool=[],lookup=new Map()
  function cell(point,floor,fare,stair=null){
    const id=[floor,fare,...point.map(x=>Math.round(x*1e6)),stair?.s.id,stair?.s.from.id,stair?.t].join('/')
    if(!lookup.has(id)){
      lookup.set(id,pool.length)
      pool.push({point:point.slice(),floor,fare,stair})
    }
    return lookup.get(id)
  }
  const entries=[origin,...links.filter(l=>l.kind==='elevator'&&l.eligible&&l.directionKnown).map(l=>l.to)]
  function nearest(p,r=.34){
    // Calls are allowed only at an initialized origin or a registered lift
    // landing. Ambiguous floors sharing XYZ are never resolved by a goal.
    const near=entries.filter(l=>distance(p,l.point)<=r&&Math.abs(l.point[1]-p[1])<.30)
      .sort((a,b)=>distance(p,a.point)-distance(p,b.point))
    const e=near[0]
    if(!e||near.some(l=>(l.floor!==e.floor||l.paid!==e.paid)&&distance(l.point,e.point)<1e-4))return -1
    if(!probe(e,[e.point]))return -1
    return cell(e.point,e.floor,zone(e.point,e.floor,e.paid))
  }
  function staircase(w,a,dx,dz){
    if(!c.engine)return
    const input=unit(dx,dz)
    let ride=a.stair
    if(!ride){
      const pose={p:w.point,floor:a.floor,paid:a.fare,crossings:0}
      const s=api.nearby(c.engine,pose,'steps',undefined,input)
      if(!s||s.link.kind!=='stairs'||distance(w.point,s.points[0])>.12)return
      const legal=links.filter(l=>l.id===s.id&&l.from.floor===a.floor&&l.from.paid===a.fare&&
        l.to.floor===s.to.floor&&l.eligible&&l.directionKnown)
      if(legal.length!==1)return
      ride={s,t:0,start:w.point}
    }
    const s=ride.s,run=distance(s.points[0],s.points.at(-1))
    if(run<.15)return w
    const dt=Math.hypot(dx,dz)*Math.max(3,api.lengthOf(s.points))/(3*run)
    let frame=api.rideFrame(ride,dt,input)
    if(!frame.done&&frame.t>ride.t&&(1-frame.t)*api.lengthOf(s.points)<=tolerance){
      inspectRound?.(1-frame.t)
      if(finish)frame=finish(api.rideFrame,ride,dt,input,frame,api.lengthOf(s.points))
    }
    if(frame.t===ride.t)return w
    const floor=frame.done?s.to.floor:s.from.floor
    if(distance(w.point,frame.p)>Math.hypot(dx,dz)+.025)return w
    if((frame.done||frame.back)&&!probe({point:frame.p,floor,paid:a.fare},[frame.p]))return w
    const i=cell(frame.p,floor,a.fare,frame.done||frame.back?null:{...ride,t:frame.t})
    return {...w,i,point:frame.p}
  }
  function walk(w,dx,dz,d,stayOnFloor=false){
    const a=pool[w.i]
    if(!a||!Number.isFinite(d)||d<=0||d>.151||Math.abs(d-Math.hypot(dx,dz))>1e-6||
      paid(a.fare)!==(w.paid>=0)||distance(w.point,a.point)>.00001)return w
    const stairs=stayOnFloor&&!a.stair?null:staircase(w,a,dx,dz)
    if(stairs)return stairs
    let local
    try{local=cfg.probe({point:w.point,floor:a.floor,paid:a.fare})}catch{return w}
    if(distance(w.point,local.point)>.01||Math.abs(w.point[1]-local.point[1])>.10)return w
    const goal=[w.point[0]+dx,w.point[1],w.point[2]+dz]
    const q=local.walk(local.point,goal,a.floor)
    if(!q||distance(q,w.point)>d+.015||Math.abs(q[1]-w.point[1])>.27)return w
    const fare=local.paid()
    let k=w.paid
    if(fare!==a.fare){
      if(paid(fare)===paid(a.fare))return w
      const hit=probe({point:w.point,floor:a.floor,paid:paid(a.fare)},[q])
      if(hit?.hits.length!==1||hit.paid!==paid(fare))return w
      const choices=links.filter(l=>l.kind==='gate'&&l.bankId===hit.hits[0].bankId&&
        l.from.floor===a.floor&&l.from.paid===paid(a.fare)&&l.eligible&&l.directionKnown)
      if(choices.length!==1)return w
      k=paid(fare)?choices[0].bankIndex:-1
    }
    const i=cell(q,a.floor,fare)
    return {...w,i,paid:k,point:q.slice()}
  }
  const level=i=>pool[i]?.floor
  const grid={walk,nearest,level,floor:level,xyz:i=>pool[i].point.slice(),pitch:.15,
    progress:i=>pool[i]?.stair?.t??null,
    flight:i=>{
      const r=pool[i]?.stair
      return r?{id:r.s.id,a:r.s.points[0].slice(),b:r.s.points.at(-1).slice(),t:r.t}:null
    }}
  return {grid,map,probe}
}
