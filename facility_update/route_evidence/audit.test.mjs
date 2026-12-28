import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {audit} from './audit.mjs'
import {adaptWalk,replay,describe} from './stream.mjs'
import {Consensus} from '../consensus/model.mjs'

const prior=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url))).prior
test('Half-second samples retain turns, remove rider motion and omit all route labels',()=>{
  const walk=[[0,0,0],[.15,0,0],[.15,0,.15],[.75,3,.15],[.75,3,.30]]
    .map((point,i)=>({point,i,paid:i===4?1:-1}))
  const rideFrames=Array.from({length:30},(_,i)=>[.15+.6*(i+1)/30,(i+1)/10,.15])
  const trace={walk,grid:{floor:()=> '1F',pitch:.15},land:3,rideFrames}
  const {origin,observations,reference}=adaptWalk(trace)
  assert.deepEqual(observations.slice(7,11).map(q=>q.delta),[[.15,0],[0,.15],[0,0],[0,0]])
  assert.deepEqual(reference.slice(7,11),[1,2,null,3])
  const other=adaptWalk({...trace,gate:2,walk:walk.map(w=>({...w,paid:-1}))})
  assert.deepEqual(observations,other.observations)
  class Receiver {
    constructor(map,start){assert.deepEqual(Object.keys(start).sort(),['floor','paid','point'])}
    step(row){assert.deepEqual(Object.keys(row).sort(),['delta','ms','pressure']);return row}
  }
  const enriched=observations.map(q=>({...q,gate:4,link:'hidden',reference,arrival:300}))
  assert.deepEqual(replay(Receiver,null,null,null,origin,enriched),observations)
  assert.throws(()=>replay(Receiver,null,null,null,origin,observations.slice(1)))
})

test('Original app walks reach all three goals, including one complete registered elevator ride', {
  skip:!process.env.ROUTE_EVIDENCE_REAL
},async t=>{
  const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
  const model={}
  const rows=await audit(root,trace=>{
    const {origin,observations,reference}=adaptWalk(trace)
    const {map,probe}=trace
    const track=replay(Consensus,map,probe,prior,origin,observations)
    assert.equal(track.length,observations.length)
    assert.ok(track.every((q,i)=>q.ms===i*500 && q.point.every(Number.isFinite)))
    assert.ok(track.every(q=>!q.event || (q.event.eligible && q.event.directionKnown)))
    const summary=describe(trace,track,reference)
    // Causality check: withhold the last half and compare all prior outputs.
    const n=Math.floor(observations.length/2)
    const prefix=replay(Consensus,map,probe,prior,origin,observations.slice(0,n))
    assert.ok(JSON.stringify(prefix)===JSON.stringify(track.slice(0,n)))
    model[map.station]=summary
  })
  const totals=k=>rows.reduce((n,r)=>n+r[k],0)
  assert.equal(totals('distinct'),48)
  assert.equal(totals('fare'),24)
  assert.equal(totals('level'),18)
  const pairs=rows.flatMap(r=>r.pairs)
  assert.equal(pairs.length,6)
  assert.ok(pairs.every(r=>!r.direct && r.disconnected))
  assert.deepEqual(pairs.filter(r=>r.reason==='height').map(r=>r.riseMm).sort(),[3078,5040])
  const byId=Object.fromEntries(rows.map(r=>[r.id,r.report]))
  assert.ok(rows.every(r=>r.report.gateCount===1))
  const south=byId['st-1017']
  assert.equal(south.rideCount,1)
  assert.equal(south.rideTicks,157)
  assert.ok(south.beforeSeam && !south.originalLandingToGate)
  assert.deepEqual(south.gateLabels,['2F','1F'])
  assert.equal(south.heightSpreadMm,0)
  assert.equal(south.seamOffset,0)
  const north=byId['st-1019']
  assert.equal(north.lastUpperToTreadSteps,1)
  assert.equal(north.lastUpperToTreadMm,271)
  assert.equal(north.paidHeightMm,-6150)
  assert.equal(byId['st-0158'].paidHeightMm,5444)
  assert.equal(byId['st-0158'].paidHeightSteps,38)
  // These are observed failures in the frozen model, not criteria for
  // accepting new models. In particular 0 cm alone cannot pass a route.
  for(const row of rows){
    const m=model[row.id]
    t.diagnostic(JSON.stringify({station:row.id,walkSteps:row.report.steps,...m}))
    assert.equal(m.prematureGate,false)
  }
})
