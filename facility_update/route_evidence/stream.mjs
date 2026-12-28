import assert from 'node:assert/strict'
import {distance,vector} from '../surface.mjs'

// One clock for all stations. Coordinates stay in this offline adapter.
// Keep corners; combine at most four collinear 15 cm engine steps. Do not
// check a facility ID, gate tick, floor or destination to place a sample.
export function adaptWalk({grid,walk,land,rideFrames}) {
  assert.ok(walk.length>1 && grid.pitch>0 && grid.pitch<=.16)
  const first=walk[0]
  const origin={point:first.point.slice(),floor:grid.floor(first.i),paid:first.paid>=0}
  const observations=[], reference=[]
  const emit=(point,delta,at)=>{
    const dy=point[1]-origin.point[1]
    assert.ok(Number.isFinite(dy) && Math.hypot(...delta)<=1.5)
    observations.push({ms:500*observations.length,delta,pressure:1000*Math.exp(-dy/8434.5)})
    reference.push(at)
  }
  for(let i=0;i<=6;i++)emit(first.point,[0,0],0)
  assert.equal(land>0,!!rideFrames.length)
  for(let i=1;i<walk.length;){
    if(i===land){
      // Existing animation is 30 Hz. Preserve its measured height samples
      // at 2 Hz and hold the last frame to complete the final half second.
      // A moving cabin or offset door is not evidence of a pedestrian step.
      for(let j=0;j<rideFrames.length;j+=15){
        const end=Math.min(j+15,rideFrames.length)
        emit(rideFrames[end-1],[0,0],end===rideFrames.length?i:null)
      }
      assert.ok(distance(rideFrames.at(-1),walk[i].point)<1e-5)
      i++
      continue
    }
    const start=walk[i-1].point, v=vector(start,walk[i].point)
    assert.ok(Math.hypot(...v)<=.16)
    let end=i
    while(end+1<walk.length && end+1!==land && end-i<3){
      const p=walk[end+1].point, d=vector(walk[end].point,p)
      if(Math.hypot(d[0]-v[0],d[1]-v[1])>1e-6 || Math.abs(p[1]-start[1])>.55)break
      end++
    }
    const point=walk[end].point
    emit(point,vector(start,point),end)
    i=end+1
  }
  for(let i=0;i<8;i++)emit(walk.at(-1).point,[0,0],walk.length-1)
  return {origin,observations,reference}
}

// Deliberately no access to reference indices, navigation, destination,
// ground truth or the engine walker. Use existing registered map links.
export function replay(Type,map,probe,prior,origin,observations) {
  const filter=new Type(map,origin,prior,probe)
  return observations.map(({ms,delta,pressure},i)=>{
    assert.equal(ms,i*500)
    assert.ok(Array.isArray(delta)&&delta.length===2&&Math.hypot(...delta)<=1.5)
    return filter.step({ms,delta:delta.slice(),pressure})
  })
}

// Endpoint agreement alone cannot establish whether distinct facilities were
// recognised, especially on trips that start and finish on the same level.
export function describe(trace,track,reference) {
  const {walk,grid,gate}=trace
  const goal=walk.at(-1), end=track.at(-1)
  const events=track.filter(q=>q.event)
  const gateAt=reference.findIndex(i=>i!==null && i>=gate)
  assert.ok(gateAt>0)
  return {samples:track.length,events:events.length,
    gateCorrect:track.some((q,i)=>i>=gateAt && q.event?.kind==='gate' &&
      q.event.bankIndex===walk[gate].paid && q.event.to.paid===true),
    prematureGate:track.some((q,i)=>i<gateAt && q.event?.kind==='gate'),
    pending:!!end.pending,paidMatches:end.paid===(goal.paid>=0),
    floorMatches:!end.pending && end.floor===grid.floor(goal.i),
    distanceCm:Math.round(distance(end.point,goal.point)*100),
    eventsByKind:events.map(r=>r.event.kind)}
}
