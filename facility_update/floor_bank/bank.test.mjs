import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {experiment,perturb} from './experiment.mjs'

test('Noise uses sensor rows only and is reproducible',()=>{
  const s=Array.from({length:12},(_,i)=>({ms:i*500,delta:[.4,.1],pressure:1000}))
  const extra=s.map(p=>({...p,destination:'unused',gate:1,point:[0,0,0],paid:false}))
  const a=perturb(s,1)
  assert.deepEqual(a,perturb(extra,1))
  assert.notDeepEqual(a,perturb(s,9))
  assert.deepEqual(a.slice(0,5),perturb(s.slice(0,5),1))
  assert.ok(a.every(q=>Object.keys(q).sort().join('/')==='delta/ms/pressure'))
})

test('Replay committed comparisons and controls with unmodified app surfaces',async()=>{
  const r=await experiment()
  const prior=JSON.parse(readFileSync(new URL('./scores.json',import.meta.url)))
  for(const key of ['totals','station','negative'])assert.deepEqual(r[key],prior[key])
  assert.equal(r.totals.reverse_multiple.pass,1)
  assert.equal(r.totals.clean_multiple.pass,r.totals.clean_single.pass)
  assert.ok(r.totals.drift_multiple.pass>r.totals.drift_single.pass)
  for(const g of Object.values(r.totals))assert.equal(g.early,0)
  for(const [k,g] of Object.entries(r.negative)){
    assert.equal(g.gate,0)
    if(!k.startsWith('before_'))assert.equal(g.level,0)
  }
  assert.equal(r.processing.single.n,r.processing.multiple.n)
})
