import assert from 'node:assert/strict'
import test from 'node:test'
import {PhoneAdapter,observed,admit} from './bridge.mjs'

const tick=seconds=>({seconds,gyro:[[seconds-.125,0,0,0],[seconds,0,0,0]],
  accel:[[seconds-.125,0,0,10.5],[seconds,0,0,10.5]],
  gravity:[[seconds-.125,0,0,9.81]],pressure:[[seconds-.1,1001],[seconds,1000]]})

test('the adapter emits the first graph tick after two available phone samples',()=>{
  const motion={step:b=>b.seconds===.25?null:{ms:500,delta:[.20,0],motion:'moving',pressure:1000}}
  const f=new PhoneAdapter(motion)
  assert.equal(f.step(tick(.25)),null)
  const out=f.step(tick(.50),{1:'here'})
  assert.equal(out.original.pressure,1000)
  assert.equal(out.packets.walk.pressure,1000.5)
  assert.equal(out.packets.walk.ms,0)
  assert.deepEqual(out.packets.walk.delta,[.2,0])
  assert.deepEqual(out.packets.vertical.delta,[0,0])
})

test('neither future nor stale pressure is admitted',()=>{
  const a=tick(.25)
  assert.throws(()=>observed({...a,pressure:[[.251,1000]]}))
  assert.equal(observed({...a,pressure:[[0,1000]]})[3],1000)
  assert.throws(()=>observed({seconds:.5,pressure:[[.25,1000]]}))
  assert.equal(observed({seconds:.25})[3],null)
  assert.deepEqual(admit(null,[1,0]),{})
})

test('without map eligibility current displacement stays unchanged',()=>{
  const motion={step:b=>b.seconds===.25?null:{ms:500,delta:[.15,0],motion:'moving',pressure:1000}}
  const f=new PhoneAdapter(motion)
  f.step(tick(.25))
  const out=f.step(tick(.5))
  for(const x of Object.values(out.packets))assert.deepEqual(x.delta,[.15,0])
})
