// Browser-safe. Only the app's static connection inventory is accepted.
const kinds=new Set(['stairs','escalator','elevator'])
const xyz=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
const fare=v=>typeof v==='boolean'||typeof v==='string'&&!!v
const level=f=>f==='G'?0:/^B[1-9]\d*$/.test(f)?-Number(f.slice(1)):
  /^[1-9]\d*F$/.test(f)?Number(f.slice(0,-1)):NaN

function axis(points,side){
  const from=side==='from'
  const p=from?points[0]:points.at(-1)
  for(let j=1;j<points.length;j++){
    const q=from?points[j]:points.at(-1-j)
    const sign=from?1:-1,x=sign*(q[0]-p[0]),z=sign*(q[2]-p[2]),dist=Math.hypot(x,z)
    if(dist>1e-8)return [x/dist,z/dist]
  }
  return null
}

function inventory(rows,heights,decode){
  const links=[],excluded=[],seen=new Set(),geometry=new Map(),origins=new Map()
  for(const row of rows){
    const {id,kind,points,floors,fares,provenance,simulationOnly,directionKnown,travel,available}=decode(row)
    const reject=reason=>excluded.push({id,kind,reason})
    if(!kinds.has(kind)){reject('otherMovement');continue}
    if(!id||!Array.isArray(points)||points.length<2||!points.every(xyz)){
      reject('invalidPath');continue
    }
    if(!available){reject('unavailable');continue}
    const [a,b]=floors,[start,end]=[points[0],points.at(-1)]
    if(![a,b].every(k=>Number.isInteger(level(k))&&Number.isFinite(heights[k]))){
      reject('unknownLevel');continue
    }
    if(!fares.every(fare)||fares[0]!==fares[1]){reject('fareConflict');continue}
    if(a===b){reject('sameFloor');continue}
    const sign=Math.sign(end[1]-start[1])
    if(!sign||Math.sign(heights[b]-heights[a])!==sign||Math.sign(level(b)-level(a))!==sign||
      (travel!==null&&travel!==(sign===1?'up':'down'))){
      reject('directionConflict');continue
    }
    const key=JSON.stringify([id,a,b])
    if(seen.has(key))throw Error('Repeated directed connection ID')
    seen.add(key)
    const endpoint=(side,floor,point,paid)=>({side,floor,point:point.slice(),paid,
      axis:kind==='elevator'?null:axis(points,side)})
    const link={id,kind,from:endpoint('from',a,start,fares[0]),to:endpoint('to',b,end,fares[1]),
      points:points.map(p=>p.slice()),provenance,simulationOnly,directionKnown,
      operationVerified:false,fieldVerified:false,geometryPeers:0}
    links.push(link)
    const signature=JSON.stringify([a,b,points])
    const group=geometry.get(signature)??[]
    group.push(link)
    geometry.set(signature,group)
    const origin=JSON.stringify([a,start,fares[0]])
    const peers=origins.get(origin)??[]
    peers.push(link)
    origins.set(origin,peers)
  }
  for(const group of geometry.values())for(const link of group)link.geometryPeers=group.length-1
  for(const group of origins.values()){
    const n=new Set(group.map(link=>link.to.floor)).size
    for(const link of group){
      link.originChoices=group.length
      link.targetFloors=n
    }
  }
  return {links,excluded}
}

export function gangnamInventory(map,catalog,stationFareZoneAt){
  return inventory(map.connectors,map.floor_heights,r=>{
    const points=r.path_xyz,kind=r.movement
    const simulationOnly=r.operation_status==='simulation_direction_unverified'
    const registered=r.operation_status==='unknown'
    const valid=Array.isArray(points)&&points.length>=2&&points.every(xyz)
    return {id:r.id,kind,points,floors:[r.from_floor,r.to_floor],travel:r.travel_direction??'',
      available:(registered||simulationOnly)&&!!catalog.floors[r.from_floor]&&!!catalog.floors[r.to_floor],
      fares:valid?[stationFareZoneAt(r.from_floor,points[0]),stationFareZoneAt(r.to_floor,points.at(-1))]:[],
      provenance:simulationOnly?'simulation':['documented','inferred'].includes(r.evidence)?r.evidence:'registered',
      simulationOnly,directionKnown:!simulationOnly&&kind!=='escalator'&&r.registered_bidirectional===true}
  })
}
export function gangnamLinks(map,catalog,stationFareZoneAt){
  return gangnamInventory(map,catalog,stationFareZoneAt).links
}

// The app parser intentionally strips annotations. Restore just these two
// static fields from matching raw records, with no itinerary or node data.
export function gangnamMetadata(map,rawBase){
  const entries=new Map(rawBase.connectors.map(r=>[r.id,r]))
  if(entries.size!==rawBase.connectors.length)throw Error('Repeated source ID')
  const connectors=map.connectors.map(r=>{
    if(!entries.has(r.id))return r
    const src=entries.get(r.id)
    for(const k of ['from_floor','to_floor','movement','physical_connector_id',
      'facility_id','travel_direction','operation_status','path_xyz']){
      if(JSON.stringify(r[k])!==JSON.stringify(src[k]))throw Error('Original link differs')
    }
    entries.delete(r.id)
    return {...r,evidence:src.evidence,registered_bidirectional:src.registered_bidirectional}
  })
  if(entries.size)throw Error('Missing source connector')
  return {...map,connectors}
}

export function interchangeInventory(engine){
  return inventory(engine.connections,engine.data.levels,s=>{
    const kind=s.link.kind,reverse=engine.connections.some(r=>r.id===s.id&&
      r.from.id===s.to.id&&r.to.id===s.from.id)
    return {id:s.id,kind,points:s.points,floors:[s.from.floor,s.to.floor],travel:null,
      fares:[s.from.paid,s.to.paid],available:true,provenance:'schematic',
      simulationOnly:false,directionKnown:kind!=='escalator'&&(!!s.link.oneWay||reverse)}
  })
}
export function interchangeLinks(engine){
  return interchangeInventory(engine).links
}
