import assert from 'node:assert/strict'
import test from 'node:test'
import {direct,continuous} from './model.mjs'
import {vertical} from './measure.mjs'
import {read} from '../terrain/measure.mjs'
test('An unrestricted direction keeps the exact displacement and no residual',()=>{
  const r=direct(-.217,.031)
  assert.equal(r.rx,0)
  assert.equal(r.rz,0)
  assert.equal(r.dx,-.217)
  assert.equal(r.dz,.031)
  assert.equal(r.d,Math.hypot(-.217,.031))
  assert.throws(()=>continuous({map:{}}))
})
test('Arrival on the wrong side, early arrival and duplicate calls are not credited',()=>{
  const link={kind:'stairs',directionId:'up'}
  const event={event:link},row={events:[{sample:1,kind:'stairs',link}]}
  assert.equal(vertical(row,[event,{}]).early,1)
  assert.equal(vertical(row,[{},event]).complete,1)
  assert.equal(vertical(row,[{},event,event]).complete,0)
  assert.equal(vertical(row,[{},{event:{...link,directionId:'down'}}]).complete,0)
})
test('All five real-engine simulations retain the omissions and reference controls',()=>{
  const r=read('../core_recovery/summary.json')
  assert.equal(r.n,5);assert.equal(r.checks,40)
  const ref=read('../core_surface/result.json')
  for(const [key,rows] of Object.entries(r.byMap)){
    const [site,mode]=key.split('_')
    for(const [k,s] of Object.entries(rows)){
      const x=ref.scores[site][mode][k.split('_')[0]]
      assert.equal(s.points,x.ticks.total)
      assert.equal(s.absent,x.ticks.noVerticalReference)
      assert.equal(s.points,s.hit5+s.horizontal+s.floor+s.both+s.missed+s.absent)
      if(k.endsWith('_joint'))assert.equal(s.hit5,x.ticks.hit5)
    }
  }
  for(const [k,d] of Object.entries(r.changes)){
    const ctrl=r.totals[k.split('_')[0]+'_joint']
    assert.equal(r.totals[k].hit5-ctrl.hit5,d.gained-d.lost)
  }
})
