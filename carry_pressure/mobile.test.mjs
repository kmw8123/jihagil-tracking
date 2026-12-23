import test from 'node:test'
import assert from 'node:assert/strict'
import {features,loadWeights} from './portable.mjs'

const digest = async b=>Buffer.from(await crypto.subtle.digest('SHA-256',b)).toString('hex')
const WIDTH=128

function synthetic(){
  const nodes=WIDTH*3
  const at=s=>(8+WIDTH+s)*4, start=at(nodes), tail=start+nodes*8
  const b=new ArrayBuffer(tail+80)
  const d=new DataView(b)
  const put=(i,x)=>d.setUint32(i*4,x,true)
  ;[0x3150474a,1,WIDTH,nodes,2*WIDTH,2,36,5].forEach((n,i)=>put(i,n))
  for(let t=0;t<WIDTH;t++){
    const id=t*3
    put(8+t,id)
    put(8+WIDTH+id,(1<<24)|(id+2))
    put(9+WIDTH+id,36<<24)
    put(10+WIDTH+id,(36<<24)|1)
    d.setFloat64(start+id*8,1,true)
  }
  d.setFloat64(tail+8,1,true)
  d.setFloat64(tail+56,1,true)
  return b
}

test('coercion and split equality match the Python tree',async()=>{
  const b=synthetic(), f=await loadWeights(b,await digest(b))
  const x=Array(36).fill(0)
  assert.equal(f.predict(x).label,'Unknown')
  x[0]=1
  x[1]=1+1e-10
  assert.equal(f.predict(x).label,'Upstairs')
  x[1]=1.001
  new Uint8Array(b).fill(0)
  assert.equal(f.predict(x).label,'Downstairs')
  x[31]=2
  assert.throws(()=>f.predict(x))
  assert.throws(()=>f.predict([1]))
  x[31]=NaN
  assert.throws(()=>f.predict(x))
})

test('bad hash and malformed references are rejected',async()=>{
  const b=synthetic()
  await assert.rejects(loadWeights(b,'0'.repeat(64)))
  new DataView(b).setUint32((8+WIDTH)*4,1,true)
  await assert.rejects(loadWeights(b,await digest(b)))
  const c=synthetic()
  new DataView(c).setFloat64(c.byteLength-8,NaN,true)
  await assert.rejects(loadWeights(c,await digest(c)))
})

test('pressure direction and missing sensor blocks',()=>{
  const samples=Array.from({length:40},(_,i)=>[i*.1,0,0,9.8])
  const before=features(samples)
  assert.equal(before.length,36)
  assert.equal(before[0],1)
  assert.deepEqual(before.slice(12),Array(24).fill(0))
  const pressure=samples.map(([t])=>[t,1012.-.1*t])
  const withPressure=features(samples,[],pressure)
  assert.deepEqual(before.slice(0,24),withPressure.slice(0,24))
  assert.equal(withPressure[24],1)
  assert.ok(withPressure[25]>0)
  assert.deepEqual(features(samples,[],pressure.slice(0,8)),before)
  assert.throws(()=>features([...samples].reverse()))
  assert.throws(()=>features([[1,0,Number.NaN,2]]))
})


test('analytical magnitude, angular rate and altitude changes use the declared units',()=>{
  const acc = Array.from({length:16},(_,i)=>[i/4, 0, 0, i%2 ? 11 : 9])
  const gyro = acc.map(([t])=>[t,0,0,3])
  const pressure = acc.map(([t])=>[t,1000*Math.exp(-Math.floor(t)/8434.5)])
  const x=features(acc,gyro,pressure)
  assert.deepEqual(x.slice(0,12),[1,1,9,9,10,11,11,1,8,8,8,1])
  assert.deepEqual(x.slice(12,24),[1,0,3,3,3,3,3,0,0,0,0,0])
  const expected=[1,3,3,3,3/3.75,0,1,1,1,1,0,3/3.01]
  expected.forEach((v,j)=>assert.ok(Math.abs(x[j+24]-v)<1e-10))
})
