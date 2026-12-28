import test from 'node:test'
import assert from 'node:assert/strict'
import {read} from '../terrain/measure.mjs'
import {finish} from './model.mjs'

test('A 2 cm recheck can only finish through the engine, from the registered direction',()=>{
  const ride={s:{points:[[0,0,0],[2,2,0]]},t:.8}
  const approaching={t:.996,done:false,p:[1.994,1.994,0]},end={t:1,done:true,p:[2,2,0]}
  let n=0
  const call=(prev,dt,input)=>{
    n++
    assert.equal(prev,ride);assert.ok(dt>.1&&dt<.107);assert.deepEqual(input,[1,0])
    return end
  }
  assert.equal(finish(call,ride,.1,[1,0],approaching,3),end)
  for(const frame of [{...approaching,p:[2,1.979,0]},{...approaching,t:.99},{...approaching,t:.799},end])
    assert.equal(finish(call,ride,.1,[1,0],frame,3),frame)
  assert.equal(n,1)
  assert.equal(finish(()=>approaching,ride,.1,[1,0],approaching,3),approaching)
})
test('Five end-to-end simulations count pending and intermediate samples as failures',()=>{
  const wide=read('../flat_exit/wide.json')
  const narrow=read('../flat_exit/narrow.json')
  assert.equal(wide.checks,20);assert.equal(narrow.checks,8)
  assert.equal(wide.fieldVerified,false)
  for(const [key,v] of Object.entries(wide.stats)){
    for(const [name,x] of Object.entries(v)){
      assert.equal(x.hit5+x.absent+x.missed+x.horizontal+x.floor+x.both,x.points)
      assert.ok(x.hit3<=x.hit5)
      assert.equal(x.early+x.gateEarly,0)
      if(name.startsWith('drift'))assert.equal(x.all,0)
    }
    assert.equal(v.clean_both.all,1)
    assert.equal(v.clean_both.correct,2)
    assert.equal(v.clean_both.gate,1)
    if(key.endsWith('_stairs'))for(const cond of ['clean','drift']){
      const prev=narrow.stats[key][cond+'_flat']
      const next=v[cond+'_both']
      assert.deepEqual(prev,next)
    }
  }
})
test('Sensor drift regression remains visible in the same unsmoothed branch',()=>{
  const wide=read('../flat_exit/wide.json')
  const total=field=>Object.values(wide.stats).reduce((n,s)=>n+s.drift_both[field],0)
  assert.equal(total('points'),2730)
  assert.equal(total('hit5')-total('before5'),-18)
  assert.equal(total('dead'),5)
})
