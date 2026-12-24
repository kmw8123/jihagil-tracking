import test from 'node:test'
import assert from 'node:assert/strict'
import {TimeModel, Cautious, TemporalLive} from './live.mjs'

const dimensions=[[56,16],[32,16],[32,16],[32,24],[24,3]]
function weights(old=false) {
  const model=dimensions.map(([a,b],i)=>{
    const w=Array.from({length:a},()=>Array(b).fill(0))
    w[old && i<4 ? (i===0 ? 55 : 16) : 0][0]=1
    return [w,Array(b).fill(0)]
  })
  return {kind:'time',model}
}

function input(tick=0) {
  return {tick,base:[0,0,1],delta:[0,0],reference:1}
}
function decision(gain=.8,x=10) { return {point:[x,0],gain} }
function evidence() {
  const x=new Float32Array(5824)
  const loc=new Float64Array(26)
  const valid=new Uint8Array(13)
  for(let i=0;i<13;i++) loc[2*i]=10+i
  return {x,loc,valid}
}
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8)

test('oldest evidence traverses four nonoverlapping reductions',()=>{
  const {x,valid,loc}=evidence()
  x[447]=.6
  valid[0]=1
  const first=new TimeModel(weights())
  const last=new TimeModel(weights(true))
  assert.equal(first.select(x,valid,loc).gain,0)
  let s=Math.fround(.6)
  for(let i=0;i<4;i++) s=Math.fround(Math.tanh(s))
  near(last.select(x,valid,loc).gain,s)
})

test('no valid candidate, matching gains and invalid high candidate',()=>{
  const model=new TimeModel(weights())
  const {x,valid,loc}=evidence()
  assert.equal(model.select(x,valid,loc).gain,-2)
  x[0]=1
  x[448]=x[896]=.5
  valid[1]=valid[2]=1
  const r=model.select(x,valid,loc)
  assert.equal(r.index,1)
  assert.equal(r.outputs[0],-2)
  assert.deepEqual(r.point,[11,0])
})

test('reject malformed models and valid columns with missing values',()=>{
  const bad=weights()
  bad.model[0][0].pop()
  assert.throws(()=>new TimeModel(bad))
  const model=new TimeModel(weights())
  const {x,loc,valid}=evidence()
  x[0]=NaN
  valid[0]=1
  assert.throws(()=>model.select(x,valid,loc))
  assert.throws(()=>model.select(x.slice(1),valid,loc))
})

test('three of four votes, strict score boundary and inclusive two second hold',()=>{
  const c=new Cautious()
  for(let i=0;i<=11;i++){
    const vote=i%2 ? null : decision(i===2 || i>6 ? .30 : .9)
    const d=c.step(input(i),vote)
    assert.equal(d.active,i>=6 && i<=10)
    if(i===6) near(d.position[0],.85)
  }
})

test('motion compensated votes require the inclusive three metre radius',()=>{
  for(const [distance,supported] of [[3,true],[3.001,false]]){
    const c=new Cautious()
    for(let i=0;i<=4;i++){
      const f=input(i)
      f.delta=[2,0]
      const d=c.step(f,i%2 ? null : decision(.7,2*(i+1)+(i===4 ? distance : 0)))
      assert.equal(d.active,i===4 && supported)
    }
  }
})

test('gaps and reference floor mismatches reset evidence, keep no invented floor',()=>{
  const c=new Cautious()
  for(let i=0;i<5;i++) c.step(input(i),i%2 ? null : decision())
  const off=c.step({...input(5),reference:2},null)
  assert.equal(off.active,false)
  const gap=c.step({...input(6),base:[NaN,NaN,NaN]},decision())
  assert.ok(gap.position.every(Number.isNaN))
  const recovered=c.step({...input(7),base:[100,0,2],reference:2},null)
  assert.equal(recovered.active,false)
  near(recovered.position[0],3)
  assert.equal(recovered.position[2],2)
})

test('complete live stream scores every other tick and rejects duplicate order',()=>{
  const live=new TemporalLive(weights())
  const obs=evidence()
  obs.x[0]=.9
  obs.valid[0]=1
  for(let tick=0;tick<6;tick++){
    const result=live.step(tick%2 ? input(tick) : {...input(tick),...obs})
    assert.equal(result.decision===null,Boolean(tick%2))
    assert.equal(result.active,tick>=4)
  }
  assert.throws(()=>live.step(input(5)))
})
