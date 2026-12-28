import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {gangnamInventory,gangnamMetadata,gangnamLinks,interchangeInventory,interchangeLinks} from './links.mjs'
import {gangnamSupport,interchangeSupport} from './support.mjs'

const heights={G:0,B1:-4,B2:-9}
const catalog={floors:{G:{},B1:{},B2:{}}}
const fee=()=>'outside'
const row={id:'a',movement:'stairs',operation_status:'unknown',travel_direction:'down',
  from_floor:'G',to_floor:'B1',path_xyz:[[0,0,0],[0,-1,0],[1,-4,0]]}
const create=(...records)=>({connectors:records,floor_heights:heights})
const unit=(r=row)=>gangnamLinks(create(r),catalog,fee)[0]

test('an original record cannot donate metadata to a different path',()=>{
  const m=create(row),raw=create({...row,evidence:'documented',registered_bidirectional:true})
  const a=gangnamLinks(gangnamMetadata(m,raw),catalog,fee)[0]
  assert.equal(a.provenance,'documented')
  assert.equal(a.directionKnown,true)
  assert.equal(unit().directionKnown,false)
  assert.throws(()=>gangnamMetadata(m,create({...row,to_floor:'B2'})))
  assert.throws(()=>gangnamMetadata(m,create({...row,path_xyz:[row.path_xyz[0],[3,-4,0]]})))
  assert.throws(()=>gangnamMetadata(m,create(row,row)))
  assert.throws(()=>gangnamMetadata(m,create({...row,id:'unknown'})))
  assert.equal(m.connectors[0].evidence,undefined)
})
test('the declared order and axis survive a vertical first section, levels use registered heights',()=>{
  const r=unit()
  assert.deepEqual(r.from.axis,[1,0])
  assert.equal(r.to.axis[0],1)
  assert.equal(r.to.floor,'B1')
  r.points[0][1]=99
  assert.equal(row.path_xyz[0][1],0)
  assert.equal(r.from.point[1],0)
  assert.equal(unit({...row,movement:'elevator'}).from.axis,null)
  const e=unit({...row,movement:'escalator',registered_bidirectional:true,
    operation_status:'simulation_direction_unverified'})
  assert.equal(e.directionKnown,false)
  assert.equal(e.simulationOnly,true)
})
test('external fare change, same-level connector, unknown floor, invalid direction, closure and malformed geometry',()=>{
  const rejected=(r,fares=fee)=>gangnamInventory(create({...row,...r}),catalog,fares).excluded[0].reason
  assert.equal(rejected({},floor=>floor==='B1'?'line2':'outside'),'fareConflict')
  assert.equal(rejected({to_floor:'G'}),'sameFloor')
  assert.equal(rejected({to_floor:'B9'}),'unavailable')
  assert.equal(rejected({travel_direction:'up'}),'directionConflict')
  assert.equal(rejected({operation_status:'unavailable'}),'unavailable')
  assert.equal(rejected({path_xyz:[[0,0,0],[NaN,0,0]]}),'invalidPath')
  assert.equal(rejected({path_xyz:[[0,0,0],[5,1,3]]}),'directionConflict')
})
test('different destinations of a shared origin and exact geometry duplicates are distinct facts',()=>{
  const q={...row,movement:'elevator'}
  const a=gangnamLinks(create(q,{...q,id:'b'},{...q,id:'c',to_floor:'B2',
    path_xyz:[[0,0,0],[0,-9,0]]}),catalog,fee)
  assert.deepEqual(a.map(r=>r.targetFloors),[2,2,2])
  assert.deepEqual(a.map(r=>r.originChoices),[3,3,3])
  assert.deepEqual(a.map(r=>r.geometryPeers),[1,1,0])
  assert.throws(()=>gangnamLinks(create(q,q),catalog,fee))
})
test('a one-way connection is never mirrored or promoted to operationally verified',()=>{
  const a={id:'start',paid:true,floor:'G'},b={id:'end',paid:true,floor:'B1'}
  const s={id:'edge',from:a,to:b,points:row.path_xyz,link:{kind:'escalator',oneWay:true}}
  const e={connections:[s],data:{levels:heights},
    get plan(){throw Error('Route leaked')}}
  const links=interchangeLinks(e)
  assert.equal(links.length,1)
  assert.equal(links[0].directionKnown,false)
  assert.equal(links[0].operationVerified,false)
  e.connections.push({...s,id:'ramp',link:{kind:'walk',outdoorGrade:true}})
  assert.equal(interchangeInventory(e).excluded[0].reason,'otherMovement')
})
test('zero displacement on a hypothetical node disk does not prove a usable approach',()=>{
  const e={data:{levels:heights},walk(p,x,z){
    const q=[p.p[0]+x,p.p[1],p.p[2]+z]
    return Math.hypot(q[0],q[2])<1.35?{...p,p:q}:null
  }}
  const r=interchangeSupport(e,{...unit().from,paid:false})
  assert.equal(r.grounded,true)
  assert.equal(r.roundTrip,false)
  const gate=interchangeSupport({...e,walk:(p,x,z)=>({...p,p:[p.p[0]+x,0,p.p[2]+z],crossings:x||z?1:0})},
    {...unit().from,paid:false})
  assert.equal(gate.roundTrip,false)
})
test('straight 1.5 m outbound and return is independent of a failed axial approach',()=>{
  const mover={reset:(point,level)=>({grounded:true,point,level}),move:(p,d,level)=>({
    level,grounded:true,blocked:p[0]+d.x<-.01,point:[p[0]+d.x,0,p[2]+d.z]})}
  const q=gangnamSupport(mover,unit().from,fee)
  assert.equal(q.roundTrip,true)
  assert.equal(q.axial,false)
  assert.ok(q.directions>0&&q.directions<16)
  assert.equal(gangnamSupport(mover,unit().from,()=>'line2').grounded,false)
  const far={...mover,reset:()=>({level:'G',grounded:true,point:[0,.36,0]})}
  assert.equal(gangnamSupport(far,unit().from,fee).grounded,false)
})
test('reproducible structural regression counts, kept apart from field performance',()=>{
  const report=JSON.parse(readFileSync(new URL('report.json',import.meta.url)))
  for(const [name,digest] of Object.entries(report.source.analysis))
    assert.equal(createHash('sha256').update(readFileSync(new URL(name,import.meta.url))).digest('hex'),digest)
  assert.equal(report.synthetic,true)
  assert.equal(report.deployed||report.fieldVerified||report.tripCoverage,false)
  const {gangnam,ddp,wangsimni}=report.stations
  assert.equal(gangnam.total.simulationOnly,58)
  assert.equal(gangnam.multiFloorOriginPoints,6)
  assert.equal(gangnam.total.noAxisWalkBySource.simulation,14)
  assert.equal(ddp.unreachableByStraightProbe.length,1)
  assert.equal(ddp.total.links-ddp.total.bothWalk,4)
  assert.equal(wangsimni.outdoorWalkDirections,2)
  for(const r of Object.values(report.stations)){
    assert.equal(r.total.repeatedGeometry,0)
    assert.equal(r.examined,r.total.links+Object.values(r.excluded).reduce((s,n)=>s+n,0))
    assert.ok(Object.values(r.levels).every(q=>!q.nearestConflict))
    assert.equal(r.kinds.escalator.knownDirection,0)
  }
  assert.deepEqual(report.total,{examined:266,links:258,bothGrounded:258,bothWalk:254,bothAxis:174,
    noAxis:66,starts:40,walkableStarts:40})
})
