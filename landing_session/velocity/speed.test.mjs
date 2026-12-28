import test from 'node:test'
import assert from 'node:assert/strict'
import {SlopeMotion} from './speed.mjs'
const coef={version:1,reduce:[.6,.3]}
const point=(i,height)=>[i/4,1000*Math.exp(-height/8434.5)]
const engine=()=>new SlopeMotion({
  step(b){
    if(b.seconds*2%1)return null
    return b.raw
  }
},coef)
function observe(ticks,{delta=[-.15,.2],motion='moving',height=t=>t*.3,omit=[],gap=[]}={}){
  const m=engine(),rows=[]
  for(let i=1;i<=ticks;i++){
    const raw=Object.freeze({delta:Object.freeze(delta.slice()),motion:gap.includes(i)?'missing':motion,ms:i*250})
    const q=m.step({seconds:i/4,pressure:omit.includes(i)?[]:[point(i,height(i/4))],raw})
    if(q)rows.push({q,features:m.features})
    assert.deepEqual(raw.delta,delta)
  }
  return rows
}
test('No invented movement, no activation on a flat floor or pressure loss',()=>{
  for(const opts of [{motion:'stopped',delta:[0,0]},{height:()=>0},{omit:[9,10]}]){
    for(const {q,features} of observe(18,opts)){
      assert.deepEqual(q.delta,opts.delta??[-.15,.2])
      assert.deepEqual(features,[0,0])
    }
  }
  const r=observe(30,{gap:[12]})
  assert.equal(r[5].q.motion,'missing')
  assert.deepEqual(r[9].features,[0,0])
  assert.deepEqual(r[10].features,[1,0])
})
test('Scale never rotates, overshoots or changes the input, both pressure signs',()=>{
  for(const v of [.3,-.3]){
    const slow=observe(12,{height:t=>t*v})
    assert.deepEqual(slow[3].features,[0,0])
    assert.deepEqual(slow[4].features,[1,0])
    const [x,y]=slow.at(-1).q.delta
    assert(Math.abs(x+.06)<1e-10&&Math.abs(y-.08)<1e-10)
    const fast=observe(12,{delta:[0,-.75],height:t=>t*v})
    assert.deepEqual(fast.at(-1).features,[0,1])
    assert(Math.abs(fast.at(-1).q.delta[1]+.525)<1e-10)
  }
})
test('Only completed samples influence output. Opposing trends cancel.',()=>{
  assert.deepEqual(observe(14),observe(28,{height:t=>t<=3.5?t*.3:0}).slice(0,7))
  assert.deepEqual(observe(10,{height:t=>t<=1.5?t*.6:1.4-t*.35}).at(-1).features,[0,0])
  assert.throws(()=>engine().step({seconds:.25,pressure:[[.5,990]]}))
  assert.throws(()=>engine().step({seconds:.5,pressure:[]}))
  for(const reduce of [[-1,.1],[.2,1],[1],[NaN,0]]){
    assert.throws(()=>new SlopeMotion({step(){}},{version:1,reduce}))
  }
})
