import test from 'node:test'
import assert from 'node:assert/strict'
import {infer,feature,RelativePressure} from './live.mjs'
const p=y=>1013*Math.exp(-y/8434.5)
test('relative height features in metres are independent of pressure reference',()=>{
 const h=[0,.25,.5,.75,1]
 const f=feature(h.map(p))
 const g=feature(h.map(y=>.97*p(y)))
 const expected=[1,.5,.5,0,1,1,.25,.5,.25,.25,.25,.25]
 f.forEach((x,i)=>assert(Math.abs(x-expected[i])<1e-6&&Math.abs(g[i]-x)<1e-6))
 assert.equal(feature([1,2,3,4,0]),null)
})
test('measured direction alone cannot assign a floor or move a user',()=>{
 const tree=[[0,.4,1,2,0,0,0],[-2,-2,-1,-1,.1,.8,.1],[-2,-2,-1,-1,0,.1,.9]]
 const model={width:4,minimum:.65,forest:Array(96).fill(tree)}
 assert.equal(infer(model,[0,.4,.5,.8,1].map(p)).direction,1)
 const h=new RelativePressure(model,7,0)
 for(let j=0;j<4;j++)assert.equal(h.step(j*500,j*500,p(j*.3)).trend,0)
 const q=h.step(2000,2000,p(1.2))
 assert.equal(q.trend,1)
 assert(Math.abs(q.y-7.9)<1e-6)
 assert.equal(h.step(2500,2000,p(3)),null)
 assert.equal(h.step(3000,null,p(4)),null)
 assert.equal(h.step(3500,3500,p(4)).trend,0)
 assert.throws(()=>h.step(3500,3500,p(4)))
})
test('unobserved reference cannot be recovered from an unknown height',()=>{
 const h=new RelativePressure(null,8,0)
 assert.equal(h.step(0,null,null),null)
 assert.equal(h.step(500,500,p(2)),null)
 assert.equal(h.step(1000,1000,p(4)),null)
})
