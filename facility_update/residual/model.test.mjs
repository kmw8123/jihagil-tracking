import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {prior} from '../floor_bank/experiment.mjs'
import {advance,propose} from './model.mjs'
import {evaluate,measure} from './measure.mjs'

test('Rounding error is carried into the next observation and stays bounded',()=>{
  for(const pitch of [.075,.15,.18]){
    let dx=0,dz=0,x=0,z=0,rx=0,rz=0
    for(let i=0;i<501;i++){
      const a=Math.sin(.31*i)*.155,b=Math.cos(i)*.235
      const v=advance(a,b,rx,rz,pitch)
      rx=v.rx;rz=v.rz;dx+=v.dx;dz+=v.dz;x+=a;z+=b
      assert.ok(Math.abs(x-dx-rx)<1e-7&&Math.abs(z-dz-rz)<1e-7)
      assert.ok(Math.max(Math.abs(rx),Math.abs(rz))<=pitch/2+1e-8)
    }
  }
  assert.equal(propose([0,0],.15,prior,true)[0].d,0)
})
test('Unconfirmed is a failure; two valid successive points close one loss',()=>{
  const hit={same:true,d:2}
  assert.deepEqual(evaluate([hit,{pending:true},hit,{same:true,d:6},hit,hit,{same:false,d:3},{same:false,d:6}]),
    {points:8,hit3:4,hit5:4,missed:1,wrongXY:1,wrongFloor:1,both:1,loss:2,back:1})
})
test('Original and residual controls',async()=>{
  const r=JSON.parse(readFileSync(new URL('summary.json',import.meta.url)))
  if(process.env.RESIDUAL_REAL){
    const q=await measure()
    for(const k of ['totals','paired','points','negative','perStation'])assert.deepEqual(q[k],r[k])
  }
  for(const [k,s] of Object.entries(r.negative)){
    assert.equal(s.gate,0)
    if(!k.startsWith('before_'))assert.equal(s.level,0)
  }
  for(const [k,v] of Object.entries(r.totals)){
    assert.equal(r.points[k].hit5,v.within)
    assert.equal(v.early,0)
    if(k.startsWith('extra_'))assert.equal(v.cases,48)
  }
})
