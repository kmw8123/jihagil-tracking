// Isolated simulation. No new waypoint, reverse direction or live observation permission.
import {createFareAudit} from '../../../station-guide/scripts/station-fare-audit.mjs'
export const flat=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
export const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
export const needed=(v,why)=>{if(!v){const err=Error(why);err.hold=why;throw err}}
export const bits=(p,q)=>[q[0]-p[0],q[2]-p[2]]
export const heading=(x,z)=>((Math.round(4*Math.atan2(z,x)/Math.PI)+8)%8)
export const direction=(i,d)=>({x:Math.cos(i*Math.PI/4)*d,z:Math.sin(i*Math.PI/4)*d})
const command=(x,z,d)=>direction(heading(x,z),d)
export function tangent(c,progress){
  const path=c.path_xyz
  let i=1
  while(i<path.length-1 && progress>=gap(path[i-1],path[i])-1e-8){
    progress-=gap(path[i-1],path[i]);i++
  }
  while(i<path.length-1&&flat(path[i-1],path[i])<1e-8)i++
  while(i>1&&flat(path[i-1],path[i])<1e-8)i--
  const [x,z]=bits(path[i-1],path[i])
  needed(Math.hypot(x,z)>1e-8,'missing-axis')
  return {x,z}
}
export function resolveEntry({c,api,widths},p,delta){
  const raw=api.beginKeyboardTraversal({xyz:p.point,floor:p.floor},delta,c.map.connectors)
  return api.fitTraversalToLane(raw,raw?widths.get(raw.connector.physical_connector_id):undefined)
}
export function testMouth(w,conn,link){
  const {api,c}=w,mover=c.make(),floor=conn.from_floor
  const start=mover.reset(conn.path_xyz[0],floor)
  needed(start?.grounded&&!start.blocked&&start.level===floor,'start')
  const p={point:start.point,floor},zone=c.stationFareZoneAt(floor,p.point)
  needed(api.canEnterFareConnector(zone,conn),'fare')
  const first=tangent(conn,0),key=command(first.x,first.z,.1)
  const back=resolveEntry(w,p,{x:-key.x,z:-key.z})
  needed(back?.connector.id!==conn.id,'reverse-boarded')
  needed(!resolveEntry(w,p,{x:0,z:0}),'stationary-boarded')
  let active=resolveEntry(w,p,key)
  needed(active?.connector.id===conn.id,'entry-rejected-or-ambiguous')
  const still=api.stepKeyboardTraversal(active,{x:0,z:0},.1)
  needed(!still.moved&&!still.completed&&still.progress===active.progress,'still-moved')
  for(let k=0;k<1800;k++){
    const t=tangent(conn,active.progress)
    const frame=api.stepKeyboardTraversal(active,command(t.x,t.z,.1),.1)
    needed(frame.moved&&!frame.returned,'animation')
    needed(gap(p.point,frame.positionXYZ)<=.100001,'jump')
    needed(frame.floor===(frame.completed?conn.to_floor:floor),'wrong-floor')
    p.point=frame.positionXYZ
    if(frame.completed){
      const landing=mover.reset(p.point,frame.floor)
      needed(landing?.grounded&&!landing.blocked&&landing.level===frame.floor,'unsupported-end')
      needed(c.stationFareZoneAt(frame.floor,landing.point)===zone,'zone-lost')
      needed(gap(p.point,landing.point)<.10&&gap(p.point,link.to.point)<.10,'landing-gap')
      return k+1
    }
    active=frame.active
  }
  needed(false,'timeout')
}

// Independent of inference. Each event is generated only after observing actual simulator state.
export function follow(w,start,plan,goal,expectedLine){
  const {c,api}=w,mover=c.make(),gates=c.scene.gatePassages
  const initial=api.initialFareZone(start.level,start.position)
  needed(initial==='outside','initial-fare')
  const row={frames:0,gates:[],crossedGates:[]}
  const audit=createFareAudit({row,plan,gates,initial,target:expectedLine,zoneAt:c.stationFareZoneAt,
    sides:api.fareGateSides,radius:api.GATE_PASSAGE_LIMITS.avatarRadius,walkFareStep:api.walkFareStep,
    canEnterFareConnector:api.canEnterFareConnector})
  const spawn=mover.reset(start.position,start.level)
  needed(spawn.grounded&&!spawn.blocked&&spawn.level===start.level&&gap(start.position,spawn.point)<.30,'spawn')
  let p={point:spawn.point,floor:start.level},active=null,contacts=0,sec=0
  audit.checkPoint(p.point,p.floor,'spawn')
  const trace=[],events=[],tick=1/30,max=api.positionLabStepDistance(false,tick)
  const push=(kind,land=false)=>trace.push({sec,point:p.point.slice(),floor:p.floor,paid:row.fare.current,kind,land})
  push('walk')
  function advance(key,budget,expected){
    const dt=Math.min(tick,budget/api.POSITION_LAB_SPEEDS.walk)
    const step=api.positionLabStepDistance(false,dt),delta=direction(key,step)
    sec+=dt;row.frames++
    const entry=active??resolveEntry(w,p,delta)
    if(entry){
      const conn=entry.connector
      needed(conn.id===expected&&conn.movement!=='elevator','unexpected-entry')
      if(!active)audit.enter(conn,p.point,p.floor)
      const frame=api.stepKeyboardTraversal(entry,delta,step)
      needed(frame.moved&&!frame.returned,'stalled')
      needed(gap(p.point,frame.positionXYZ)<=step+.00001,'animation-budget')
      audit.frame(p.point,frame.positionXYZ,p.floor,frame.floor,conn)
      active=frame.active
      p={point:frame.positionXYZ,floor:frame.floor}
      if(frame.completed){
        const landing=mover.reset(p.point,p.floor)
        needed(landing?.grounded&&!landing.blocked&&landing.level===p.floor,'unsupported-landing')
        audit.land(conn,p.point,landing.point,p.floor)
        p.point=landing.point
        events.push({kind:conn.movement,id:conn.id,frame:row.frames})
      }
      push(conn.movement,frame.completed)
      return frame.completed?'arrived':'active'
    }
    const next=api.moveKeyboardOnSurface(mover,p.point,delta,p.floor)
    needed(next?.grounded&&next.level===p.floor&&gap(p.point,next.point)<=step+.32,'surface')
    if(next.blocked)contacts++
    const before=row.fare.crossings.length
    audit.frame(p.point,next.point,p.floor,p.floor,null)
    if(row.fare.crossings.length!==before)events.push({kind:'gate',frame:row.frames})
    p.point=next.point;push('walk')
    return 'walk'
  }
  function toward(q,expected,tol){
    let waiting=0,best=flat(p.point,q)
    for(let n=0;n<500&&flat(p.point,q)>tol;n++){
      const [x,z]=bits(p.point,q),k=heading(x,z),u=direction(k,1)
      const side=u.x*z-u.z*x>=0?1:-1,turn=[0,1,-1,2,-2][waiting%5]
      const moved=advance((k+8+side*turn)%8,Math.min(flat(p.point,q),turn?.07:max),expected)
      if(moved!=='walk')return moved
      const d=flat(p.point,q)
      if(d<best-.002){best=d;waiting=0}else waiting++
      needed(waiting<12,'blocked')
    }
    needed(flat(p.point,q)<=tol,'timeout')
    return 'walk'
  }
  for(let j=0;j<plan.legs.length;j++){
    const l=plan.legs[j]
    needed(p.floor===l.floor,'plan-floor')
    if(!l.toFloor){
      const k=plan.legs.findIndex((a,i)=>i>j&&a.toFloor)
      for(const point of l.points){
        const a=toward(point,plan.legs[k]?.connectorId,.13)
        if(a!=='walk'){needed(k>j&&a==='active','early-end');j=k-1;break}
      }
      continue
    }
    const conn=c.map.connectors.find(q=>q.id===l.connectorId)
    needed(conn&&conn.movement===l.kind&&conn.from_floor===l.floor&&conn.to_floor===l.toFloor,'unmapped')
    if(!active)toward(conn.path_xyz[0],conn.id,.028)
    for(let i=0;;i++){
      const t=tangent(conn,active?.progress??0)
      const move=advance(heading(t.x,t.z),max,conn.id)
      if(move==='arrived')break
      needed(i<1500&&(move!=='walk'||i<=7),'entry-or-timeout')
    }
  }
  audit.finish(p.point,p.floor)
  needed(row.fare.verified&&row.fare.crossings.length===1,'gate-count')
  needed(row.fare.expected.length===1&&row.fare.expected[0].id===row.fare.crossings[0].id,'wrong-gate')
  needed(p.floor===plan.legs.at(-1).floor&&gap(goal,p.point)<=.85&&gap(goal,plan.legs.at(-1).points.at(-1))<.20,'screen-door')
  return {trace,events,contacts,steps:row.fare.groundFrames,animated:row.fare.animatedFrames,
    maxSeam:row.fare.maxLandingMetres,maxFrame:row.fare.maxStepMetres,door:gap(goal,p.point)}
}
