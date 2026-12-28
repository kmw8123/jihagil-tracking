import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {oneTick} from './model.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {measure} from './measure.mjs'

const grid={nearest:()=>0,xyz:()=>[0,0,0],floor:()=>0,pitch:.15}
function simulate(steps){
  const M=oneTick(grid,{local:[{}]})
  const m=new M({links:[]},{floor:0,point:[0,0,0],paid:false},prior,null)
  return steps.map((h,i)=>m.step({ms:i*500,pressure:h==null?null:1000*Math.exp(-h/8434.5),delta:[0,0]}))
}
test('One provisional tick preserves only earlier valid candidates',()=>{
  for(const sign of [1,-1]){
    const s=simulate([0,0,.4*sign,0])
    assert.ok(s[2].pending&&s[2].grace&&!s[2].event&&s[2].beam===1)
    assert.ok(!s[3].pending&&!s[3].event&&s[3].beam===1)
    for(const invalid of [[.4*sign,.4*sign],[.6*sign],[null]]){
      const m=simulate([0,0,...invalid,0])
      assert.ok(m.at(-1).beam===0&&m.at(-1).pending)
    }
  }
})
test('Original control, synthetic trials and negative controls reproduce',async()=>{
  const out=await measure()
  const expected=JSON.parse(readFileSync(new URL('summary.json',import.meta.url)))
  for(const k of ['totals','extra','negative'])assert.deepEqual(out[k],expected[k])
  for(const [k,v] of Object.entries(out.negative)){
    assert.equal(v.gate,0)
    if(!k.startsWith('before_'))assert.equal(v.level,0)
  }
  for(const [k,v] of Object.entries(out.extra)){
    assert.equal(out.totals[k+'_held'].pass-out.totals[k+'_original'].pass,v.gained-v.lost)
    assert.equal(out.totals[k+'_held'].early,0)
  }
})
