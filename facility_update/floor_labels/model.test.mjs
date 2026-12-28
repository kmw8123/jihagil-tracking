import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Consensus} from '../consensus/model.mjs'
import {observations as noisy} from '../consensus/city.mjs'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk,replay,describe} from '../route_evidence/stream.mjs'
import {candidate} from './model.mjs'
import {materials} from './source.mjs'
import {distance,vector} from '../surface.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const prior=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url))).prior
const turns=track=>track.flatMap(q=>q.movement?[q.movement]:[])
const crossed=track=>track.flatMap(q=>q.event?.kind==='gate'?[q.event.direction]:[])
const current=r=>({matched:r.gateCorrect && r.floorMatches && r.paidMatches &&
    !r.prematureGate && r.distanceCm<=500,late:r.pending,gate:r.gateCorrect,
  paid:r.paidMatches,floor:r.floorMatches,cm:r.distanceCm})
function stop(rows){
  const out=rows.slice()
  for(let i=0;i<12;i++)out.push({ms:out.length*500,delta:[0,0],pressure:rows.at(-1).pressure})
  return out
}

function reverseWalk(t){
  const {grid}=t
  assert.equal(t.rideFrames.length,0)
  const points=t.walk.slice().reverse()
  let w=points[0],n=0
  for(const q of points.slice(1)){
    const [x,z]=vector(w.point,q.point)
    const next=grid.walk(w,x,z,Math.hypot(x,z))
    assert.ok(next.i===q.i && next.paid===q.paid && !next.transferred && distance(next.point,q.point)<.001)
    if(next.paid!==w.paid)n++
    w=next
  }
  assert.equal(n,1)
  return adaptWalk({grid,walk:points,land:-1,rideFrames:[]})
}

test('Source evidence only, two directions, negative controls and unchanged unsupported station',async t=>{
  let valid=0,after=0,before=0,drift=0
  const rows=await audit(root,trace=>{
    const {grid,map,probe,gate}=trace
    const cert=materials(root,grid,map)
    const Type=candidate(grid,cert)
    const {origin,observations:input,reference}=adaptWalk(trace)
    const apply=(signals,T=Type,start=origin)=>replay(T,map,probe,prior,start,signals)
    const control=apply(input,Consensus), update=apply(input)
    const score=track=>current(describe(trace,track,reference))
    const earlier=score(control), result=score(update)
    for(const track of [control,update])assert.equal(describe(trace,track,reference).prematureGate,false)
    const changed=noisy({truth:input.map(o=>({step:o.delta,h:-8434.5*Math.log(o.pressure/1000)}))},'drift')
    const stress=score(apply(changed))
    before+=+earlier.matched;after+=+result.matched;drift+=+stress.matched
    const first=reference.findIndex(i=>i!=null&&i>=gate)
    const prefix=apply(input.slice(0,first))
    assert.ok(JSON.stringify(prefix)===JSON.stringify(update.slice(0,first)))
    assert.deepEqual(crossed(apply(stop(input.slice(0,first)))),[])
    assert.deepEqual(crossed(apply(stop(input.slice(0,first+1)))),[])
    const wrong=input.map(q=>({...q,pressure:1e6/q.pressure}))
    const silent=input.map(q=>({...q,pressure:null}))
    const flat=input.map(q=>({...q,pressure:1000}))
    for(const signals of [wrong,silent,flat]){
      const adverse=apply(signals)
      assert.deepEqual(turns(adverse),[])
      assert.ok(!adverse.some(q=>q.event?.labelOnly))
      assert.ok(!adverse.some(q=>q.material))
    }
    if(map.station==='st-1017'){
      assert.equal(cert.local.length,2)
      assert.equal(cert.tread,null)
      assert.deepEqual(crossed(update),['forward'])
      assert.deepEqual(turns(update),[])
      assert.deepEqual(describe(trace,update,reference).eventsByKind,['elevator','gate'])
      const at=reference[first]
      const pre=trace.walk[reference[first-1]],post=trace.walk[at]
      assert.equal(cert.crossing(pre,post,null),null)
      const auth=map.links.find(l=>l.kind==='elevator'&&l.eligible)
      assert.equal(cert.crossing(pre,post,auth)?.direction,'forward')
      assert.equal(cert.crossing(post,pre,auth)?.direction,'reverse')
      assert.equal(cert.crossing(pre,pre,auth),null)
      assert.ok(result.matched)
    }else if(map.station==='st-1019'){
      assert.equal(cert.local.length,0)
      assert.ok(cert.tread)
      assert.deepEqual(crossed(update),['forward'])
      assert.deepEqual(turns(update),['stairs-up','stairs-down'])
      assert.ok(result.matched)
      const reverse=reverseWalk(trace)
      const back=apply(reverse.observations,Type,reverse.origin)
      assert.deepEqual(crossed(back),['reverse'])
      assert.deepEqual(turns(back),['stairs-up','stairs-down'])
      // Find the physical switchback from the two registered sections,
      // solely to place a negative test, never as a filter input.
      const shared=grid.data.stairs.find(s=>grid.data.stairs.some(t=>s!==t&&s.b[1]===t.a[1]))
      assert.ok(shared)
      const at=reverse.reference.findIndex(i=>i!==null&&trace.walk.at(-1-i).paid===-1&&
        Math.abs(trace.walk.at(-1-i).point[1]-shared.b[1])<.001)
      assert.ok(at>0)
      const pause=apply(stop(reverse.observations.slice(0,at+1)),Type,reverse.origin)
      assert.ok(pause.at(-1).pending)
      assert.deepEqual(turns(pause),['stairs-up'])
      assert.equal(back.at(-1).floor,origin.floor)
      assert.equal(back.at(-1).paid,origin.paid)
      assert.ok(!back.at(-1).pending && distance(back.at(-1).point,origin.point)<.025)
    }else{
      assert.equal(cert.local.length,0)
      assert.equal(cert.tread,null)
      assert.ok(JSON.stringify(update)===JSON.stringify(control))
      assert.equal(result.late,true)
    }
    t.diagnostic(JSON.stringify({id:map.station,earlier,result,stress,turns:turns(update)}))
    valid++
  })
  assert.equal(rows.length,3)
  assert.equal(valid,3)
  assert.equal(before,0)
  assert.equal(after,2)
  t.diagnostic(JSON.stringify({before,after,drift,developmentOnly:true}))
})
