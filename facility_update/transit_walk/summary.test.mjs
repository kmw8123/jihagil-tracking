import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {load,combine,check,reference} from './merge.mjs'
const aggregate=load('summary.json')
test('two 51-station scans reproduce all 102 stations and preserve their original cohort',()=>{
  assert.deepEqual(aggregate,combine(load('part0.json'),load('part1.json')))
  check(aggregate)
  const r=aggregate
  assert.equal(r.all.arrived,3646)
  assert.equal(r.all.strictGate,3631)
  assert.equal(r.normal.rides,0)
  assert.equal(r.normal.normalLift,0)
  assert.equal(r.elevator.rides,3350)
  assert.equal(r.normal.preEnhanced-r.normal.preBaseline,59)
  assert.equal(r.normal.postEnhanced-r.normal.postBaseline,18)
  assert.equal(r.normal.enhanced,701)
  assert.equal(r.elevator.enhanced,1366)
  assert.equal(r.normal.otherPath,701)
  assert.equal(r.normal.unchangedPath??0,0)
})
test('old 449 rows, 11 probes, 194 sampled routes and a changed menu group are not additive',()=>{
  const {historical,history}=reference(aggregate)
  assert.equal(historical.remaining,422)
  assert.equal(historical.associatedMenus,29)
  assert.equal(aggregate.fixedReplay,27)
  assert.equal(aggregate.fixedGraph,20)
  assert.equal(aggregate.subset.steps,174203)
  const z=load('controls.json'),current=load('changed.json')
  assert.equal(history.matchedAttempts,10)
  assert.equal(history.matchedStarts,z.matched)
  assert.equal(z.starts,z.matched+z.changedCount)
  assert.equal(z.heldPriorMenus+history.matchedMenus,history.menus)
  assert.equal(current.matchedAsHistorical,false)
  assert.equal(current.current,z.currentSameStart)
  assert.equal(current.historicalMenus,z.heldPriorMenus)
  assert.equal(current.normal.arrived+current.elevator.arrived,current.current)
})
test('recovered landings, then flat-route reservation, replayed on the same 49 normal menus',()=>{
  const first=load('sinseol.json'),final=load('reserved.json')
  for(const k of ['passed','held','total','baselineReplay','normalLifts','initial','apron','extension'])
    assert.deepEqual(first[k],final[k])
  assert.equal(first.total,aggregate.sinseol.normal.arrived)
  assert.equal(first.normalLifts,0)
  assert.equal(first.extension.arrived,6)
  assert.equal(final.reserved.arrived,first.extension.arrived+first.extension.heldoverlap)
  assert.equal(final.reserved.arrived,final.reserved.bothFlights)
  assert.equal(final.reserved.arrived,final.reserved.extended)
  assert.equal(final.reserved.arrived+final.reserved.heldboth+final.reserved.heldbefore+final.reserved.heldafter,final.total)
  assert.equal(final.reserved.arrived,Object.values(final.line).reduce((a,b)=>a+(b.arrived??0),0))
  assert.equal(final.routeAuthorization,false)
})
test('only small aggregates without sequences or route identifiers are stored',()=>{
  for(const file of readdirSync(new URL('./',import.meta.url)).filter(f=>f.endsWith('.json'))){
    const data=readFileSync(new URL(file,import.meta.url))
    assert.ok(data.length<500000)
    JSON.parse(data,(k,v)=>{
      assert.ok(!Array.isArray(v))
      assert.ok(!/^(id|bankId|stationId|directionId|cell|coords|point|route|lon|lat|bssid)$/i.test(k))
      return v
    })
  }
})
