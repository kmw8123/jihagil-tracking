// NIST development sensor replay. Input has no location, participant or segment fields.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {decode} from '../../stride_bridge/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'

const model = readFileSync(process.argv[2])
const digest = JSON.parse(readFileSync(new URL('../../pace_transfer/portable.json',import.meta.url))).digest
assert.equal(createHash('sha256').update(model).digest('hex'),digest)
const pace = decode(model)
const weights = process.argv[3] ? JSON.parse(readFileSync(process.argv[3])) : null
const SlopeMotion = weights ? (await import('./speed.mjs')).SlopeMotion : null
const channels = {1:'accel',4:'gyro',9:'gravity',6:'pressure'}
const bytes = readFileSync(0)
assert(bytes.length>0 && bytes.length%40===0)

function replay(end, includePressure=true){
  const before = new Displacement(pace,0)
  const after = weights ? new SlopeMotion(new Displacement(pace,0), weights) : null
  const reports = []
  const batch = ms=>({seconds:ms/1000,accel:[],gyro:[],gravity:[],pressure:[]})
  let previous=-1,until=250,rows=batch(until)
  function step(){
    const left=before.step(rows)
    const right=after ? after.step(rows) : null
    if(after)assert.equal(Boolean(left),Boolean(right))
    if(left){
      if(after){
        assert.equal(right.motion,left.motion)
        const [x,z]=left.delta,[u,v]=right.delta
        const old=Math.hypot(x,z), reduced=Math.hypot(u,v)
        assert(reduced<=old+1e-9 && reduced>=.35*old-1e-9)
        assert(Math.abs(x*v-z*u)<1e-9 && x*u+z*v>=0)
      }
      const frame=[]
      for(const p of after?[left,right]:[left]){
        assert.equal(p.ms,(reports.length+1)*500)
        assert(p.delta.length===2 && p.delta.every(Number.isFinite))
        assert(['missing','stopped','moving'].includes(p.motion))
        if(p.motion!=='moving')assert.equal(Math.hypot(...p.delta),0)
        frame.push([...p.delta,p.motion])
      }
      reports.push(frame)
    }
    until+=250
    rows=batch(until)
  }
  for(let i=0;i<bytes.length && i<end;i+=40){
    const ms=bytes.readDoubleLE(i)
    const key=channels[bytes.readDoubleLE(i+8)]
    assert(Number.isSafeInteger(ms)&&ms>=0&&ms>=previous&&key)
    while(ms>until)step()
    if(key==='pressure'){
      const p=bytes.readDoubleLE(i+16)
      assert(p>=250&&p<=1150)
      if(includePressure)rows.pressure.push([ms/1000,p])
    }else{
      const v=[16,24,32].map(j=>bytes.readDoubleLE(i+j))
      assert(v.every(Number.isFinite))
      rows[key].push([ms/1000,...v])
    }
    previous=ms
  }
  if(previous===until)step()
  return reports
}

const frames=replay(bytes.length)
// Truncate only after all observations sharing a receipt time have been consumed.
let cut=Math.floor(bytes.length/80)*40
while(cut<bytes.length&&bytes.readDoubleLE(cut)===bytes.readDoubleLE(cut-40))cut+=40
const prefix=replay(cut)
assert(prefix.length>0&&prefix.length<frames.length)
assert.deepEqual(prefix,frames.slice(0,prefix.length))
if(weights){
  for(const [a,b] of replay(bytes.length,false))assert.deepEqual(a,b)
}
process.stdout.write(JSON.stringify(frames))
