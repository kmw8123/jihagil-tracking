import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {moves} from '../floor_bank/bank.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {continuous} from './proposal.mjs'
import {measure} from './measure.mjs'

test('Continuous motion between cells is retained in all directions',()=>{
  assert.equal(moves([.21,0],.15,prior).length,0)
  assert.deepEqual(moves([.225,0],.15,prior).map(v=>v.dx),[.30])
  for(let j=0;j<24;j++){
    const angle=j*Math.PI/12
    for(const d of [0,.075,.15,.21,.225,.3,.6,1.42]){
      const xy=[Math.cos(angle)*d,Math.sin(angle)*d]
      const r=continuous(xy,.15,prior)
      assert.equal(r.filter(v=>Math.hypot(v.dx-xy[0],v.dz-xy[1])<1e-7).length,1)
      assert.ok(r.every(x=>x.d<=1.5+1e-8))
      assert.deepEqual(r.slice(0,moves(xy,.15,prior).length),moves(xy,.15,prior))
    }
  }
})
for(const second of [false,true]){
  test(second?'Only attempt rescue on exhaustion':'Try all observations against the same map',async()=>{
    const out=await measure(second)
    const prior=JSON.parse(readFileSync(new URL(second?'rescue.json':'results.json',import.meta.url)))
    for(const k of ['totals','emptiness','negative'])assert.deepEqual(out[k],prior[k])
    for(const [k,t] of Object.entries(out.negative)){
      assert.equal(t.gate,0)
      if(!k.startsWith('before'))assert.equal(t.level,0)
    }
    for(const q of Object.values(out.totals))assert.equal(q.early,0)
    if(second){
      const original=JSON.parse(readFileSync(new URL('results.json',import.meta.url)))
      for(const [k,v] of Object.entries(original.totals)){
        if(k.endsWith('_original'))assert.deepEqual(out.totals[k],v)
      }
    }
  })
}
