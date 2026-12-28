import assert from 'node:assert/strict'
import test from 'node:test'
import {read} from '../terrain/measure.mjs'
import {run} from './axes.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {Bearing} from './model.mjs'
import {other} from './measure.mjs'

test('Posterior remains a distribution, preserves observed lengths and is causal',()=>{
  const inputs=[[1,.15],[0,0],[0,1],[-.2,-.8],[1,0],[-1,.1]]
  const f=rows=>{
    const m=new Bearing(prior)
    return rows.map(d=>{
      const q=m.update(d)
      assert.ok(Math.abs(m.p.reduce((a,b)=>a+b,0)-1)<1e-10&&m.p.every(x=>x>=0))
      assert.ok(Math.abs(Math.hypot(...q)-Math.hypot(...d))<1e-10)
      return q
    })
  }
  const ans=f(inputs)
  for(let i=1;i<inputs.length;i++)assert.deepEqual(f(inputs.slice(0,i)),ans.slice(0,i))
  assert.throws(()=>new Bearing({angle_rad:0}))
})
test('Clean oblique adverse example remains visible in the published report',()=>{
  const r=run()
  assert.deepEqual(r,read('../bearing/axes.json'))
  assert.equal(r.table.slanted_clean.raw.endMeanM,0)
  assert.ok(r.table.slanted_clean.posterior.endMeanM>5)
})
test('Next sample excludes both previous sets across modes',()=>{
  const row=(k,mode)=>({mode,origin:k,observations:[k]})
  const block=[...[1,2,3,4,5].map(k=>row(k,'normal')),...[3,4,5,6].map(k=>row(k,'elevator'))]
  assert.deepEqual(other(block).map(x=>x.origin),[5,6])
})
test('Identical paired controls including stop sequences and aggregate sums',()=>{
  const r=read('../bearing/summary.json'),old=read('../next_paths/summary.json')
  assert.equal(r.n,old.n)
  assert.equal(r.checks,r.n*2)
  for(const m of ['normal','elevator']){
    const k='joint_'+m,y='bearing_'+m
    assert.deepEqual(r.totals[k],old.totals[k])
    assert.deepEqual(r.stop[k],old.stop[k])
    assert.equal(r.totals[y].hit5-r.totals[k].hit5,r.comparison[y].gained-r.comparison[y].lost)
  }
})
