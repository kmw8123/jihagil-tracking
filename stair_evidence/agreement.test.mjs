import {test} from 'node:test'
import assert from 'node:assert/strict'
import {StairAgreement} from './agreement.mjs'
const up=[.15,.8,.05],down=[0,.1,.9]
function setup(events) {
  const stream=new StairAgreement('example',{push:()=>events.shift()})
  return (ms,scores=up,observedMs=ms,dx=0)=>stream.push({station:'example',ms,dx,dz:0,scores,observedMs})
}
const event=(stage='inside',entered=false,flight=3)=>[{stage,entered,flight,direction:'up'}]
const initial=()=>event('candidate')
const enter=()=>event('inside',true)
test('Only one hint per continuous visit and no level update',()=>{
  const frame=setup([initial(),enter(),event(),event('none'),initial(),enter()])
  assert.equal(frame(500).status,'waiting')
  assert.deepEqual(frame(1000),{status:'hint',direction:'up',flight:3})
  assert.equal(frame(1500).status,'acknowledged')
  assert.equal(frame(2000).status,'flat')
  assert.equal(frame(2500).status,'waiting')
  assert.equal(frame(3000).status,'hint')
})
test('Turning back or losing position cancels a pending indication',()=>{
  for(const kind of ['none','hold']){
    const frame=setup([initial(),[...enter(),...event(kind)],event()])
    assert.equal(frame(1000/2).status,'waiting')
    assert.equal(frame(1000).status,kind==='none'?'flat':'missing')
    assert.equal(frame(1500).status,'waiting')
  }
})
test('Opposite direction is not corrected into a confident hint',()=>{
  const frame=setup([initial(),enter(),event(),event()])
  frame(500,down)
  assert.equal(frame(1000,down).status,'conflict')
  frame(1500)
  assert.equal(frame(2000).status,'conflict')
})
test('Stale and out of order scores are never counted twice',()=>{
  const frame=setup([initial(),enter(),event(),event(),event()])
  assert.equal(frame(500).status,'waiting')
  assert.equal(frame(1000,up,500).status,'stale')
  assert.equal(frame(1500,up,499).status,'stale')
  assert.equal(frame(2000).status,'waiting')
  assert.equal(frame(2500).status,'hint')
})
test('No crossing with a missing displacement, wrong clock or different station',()=>{
  const frame=setup([initial()])
  assert.throws(()=>frame(500,up,501))
  assert.throws(()=>frame(500,[0,1,1]))
  frame(500)
  assert.throws(()=>frame(499))
  assert.equal(frame(1000,up,1000,NaN).status,'missing')
  assert.throws(()=>frame(1500))
  const stream=new StairAgreement('a',{push:()=>enter()})
  assert.throws(()=>stream.push({station:'b',ms:1,dx:0,dz:0}))
  assert.equal(stream.push({station:'a',ms:1000,dx:0,dz:0}).status,'missing')
})
test('Reset between flights, discontinuous scores and incomplete projection',()=>{
  const frame=setup([initial(),event('inside',true,4),event('inside',false,4),event('inside',false,4)])
  frame(500)
  assert.equal(frame(1000).status,'waiting')
  assert.equal(frame(1600).status,'waiting')
  assert.equal(frame(2100).flight,4)
  const mid=setup([event(),event(),event()])
  for(let i=1;i<=3;i++)assert.equal(mid(500*i).status,'waiting')
})
