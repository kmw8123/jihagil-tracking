import assert from 'node:assert/strict'
import test from 'node:test'
import {stopBefore,sample} from './measure.mjs'
import {read} from '../terrain/measure.mjs'

test('Both first paths and exact duplicates between modes are excluded',()=>{
  const q=(mode,v)=>({origin:{},mode,observations:[v]})
  const sel=sample([q('normal',1),q('normal',2),q('normal',3),q('elevator',2),q('elevator',3),q('elevator',4)])
  assert.deepEqual(sel,[q('normal',3),q('elevator',4)])
  assert.deepEqual(sample([q('normal',2),q('normal',2)]),[])
})
test('No information from the gate crossing or later is retained in stop input',()=>{
  const obs=[{ms:0,pressure:990,delta:[0,0]},{ms:500,pressure:992,delta:[.4,0]},
    {ms:1000,pressure:999,delta:[0,.5]}]
  const s=stopBefore(obs,2)
  assert.equal(s.length,12)
  assert.deepEqual(s.slice(0,2),obs.slice(0,2))
  for(const [j,r] of s.slice(2).entries())
    assert.deepEqual(r,{ms:1000+500*j,pressure:992,delta:[0,0]})
  assert.equal(obs.length,3)
})
test('Matched arms use the same times, include all pending and retain negative cases',()=>{
  const r=read('../next_paths/summary.json')
  assert.equal(r.scope.visited,99)
  assert.equal(r.n,r.scope.normal+r.scope.elevator)
  assert.equal(r.checks,4*r.n)
  for(const [k,x] of Object.entries(r.totals)){
    const [method,mode]=k.split('_'),control=r.totals['base_'+mode]
    assert.equal(x.points,control.points)
    assert.equal(x.noCabinReference,control.noCabinReference)
    assert.equal(x.points,x.hit5+x.wrongFloor+x.wrongXY+x.both+x.missed)
    assert.equal(x.walks,r.scope[mode])
    assert.equal(r.stop[k].cases,x.walks)
    assert.ok(r.stop[k].error+r.stop[k].clearEnd<=r.stop[k].cases)
    if(method!=='base')assert.equal(x.hit5-control.hit5,r.comparison[k].gained-r.comparison[k].lost)
  }
})
