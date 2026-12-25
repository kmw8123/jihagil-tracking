import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Inertial,Magnitudes,readForest} from './inertial.mjs'
import {loadLift,Fusion} from './portable.mjs'

function make(tick,direction=1,score=.96){
  return {tick,direction,score}
}
function feed(engine){
  for(let j=0;j<3;j++)engine.update(1+.25*j,null,[make(4+j)])
}

test('batch order and a pending decision',()=>{
  const x=new Fusion()
  feed(x)
  assert.deepEqual(x.update(2.99).wait,[])
  assert.deepEqual(x.update(3).wait,[[3,1]])
  assert.throws(()=>x.update(2.99))
  assert.deepEqual(x.update(3.01,[1,-1]).wait,[[3.01,-1]])
})

test('pressure takes priority on the deadline, never before arrival',()=>{
  const x=new Fusion()
  feed(x)
  assert.deepEqual(x.update(3,[1,-1]).wait,[[3,-1]])
  assert.deepEqual(x.update(5,null,[make(8)]).immediate,[])
  assert.deepEqual(x.update(5.01,null,[make(9)]).immediate,[[5.01,1]])
  assert.throws(()=>x.update(5.1,[0,-1]))
})

test('streaks and confidence are both needed',()=>{
  for(const [step,score] of [[2,.95],[1,.89]]){
    const x=new Fusion()
    for(let j=0;j<3;j++)x.update(1+.25*j,null,[make(4+j*step,1,score)])
    assert.deepEqual(x.update(3).wait,[])
  }
})

test('a rigid rotation preserves magnitude and gaps stay missing',()=>{
  const bins=new Magnitudes(),out=[]
  for(const row of [[0,0,3,4],[.1,-4,0,3],[.2,0,-5,0],[.6,6,8,0],[.8,0,0,1]])
    bins.push(row,(at,v)=>out.push([at,v]))
  assert.deepEqual(out,[[.6,[5,0,5,0]],[.6,null],[.8,[10,0,10,0]]])
  assert.throws(()=>bins.push([.2,0,0,0],()=>{}))
})

test('rolling window is bounded and mirror pulses reverse direction',()=>{
  for(const sign of [-1,1]){
    const x=new Inertial({predict:v=>{assert.equal(v.length,27);return .99}})
    const alarms=[]
    for(let i=0;i<400;i++){
      const z=9.80665+sign*(i<3?.7:i>=32&&i<35?-.7:0)
      const e=x.update([z,0,z,0])
      if(e?.alarm)alarms.push(e.direction)
      assert(x.window.length<=122)
    }
    assert(alarms.includes(sign))
  }
})

test('roundoff in an equal-quantile spread does not drop a sample',()=>{
  const x=new Inertial({predict:()=>0})
  assert.equal(x.update([9.8,-1.77635684e-15,9.8,0]),null)
  assert.throws(()=>x.update([9.8,-.01,9.8,0]))
})

test('corrupt files are rejected even if a checksum for bad data is provided',async()=>{
  await assert.rejects(loadLift(new Uint8Array(1024),new Uint8Array(1024)))
  const bytes=new Uint8Array(1024)
  const hash=Buffer.from(await globalThis.crypto.subtle.digest('SHA-256',bytes)).toString('hex')
  await assert.rejects(readForest(bytes,hash))
})

test('private weight packages and independent sessions',{skip:!process.env.JIHAGIL_LIFT_CACHE},async()=>{
  const root=process.env.JIHAGIL_LIFT_CACHE
  const bytes=readFileSync(root+'/lift-causal-v1.bin')
  const prior=readFileSync(root+'/lift-pressure-v1.bin')
  const models=await loadLift(bytes,prior)
  const a=models.newSession(),b=models.newSession()
  assert.deepEqual(a.update(500,{acc:[[.1,0,0,9.8]]}),[])
  assert.throws(()=>a.update(1500,{}))
  assert.throws(()=>a.update(1000,{}))
  assert.deepEqual(b.update(500),[])
  bytes[99]^=1
  await assert.rejects(loadLift(bytes,prior))
  const corrupted=readFileSync(root+'/lift-causal-v1.bin')
  prior[17]^=1
  await assert.rejects(loadLift(corrupted,prior))
})
