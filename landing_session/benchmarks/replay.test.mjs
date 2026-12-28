import assert from 'node:assert/strict'
import {replay} from './replay.mjs'

function packet(rows) {
  const data = Buffer.alloc(40*rows.length)
  rows.forEach((r,i)=>r.forEach((v,j)=>data.writeDoubleLE(v,i*40+j*8)))
  return data
}
function events(end=4000, quiet=false) {
  const rows=[]
  for (let t=0;t<=end;t+=25) {
    const amp=quiet?0:(t%100===0?1.8:-1.8)
    rows.push([t,1,0,0,9.81+amp],[t,9,0,0,9.81],[t,4,0,0,0])
  }
  return rows
}
const model = {predict:()=>1.1}
const source=events()
const complete=replay(packet(source),model)
assert.equal(complete.length,8)
for (const [dx, dz, motion] of complete) {
  assert.equal(motion,'moving')
  assert(Math.abs(dx-.55)<1e-8)
  assert.equal(dz,0)
}
for (const boundary of [500,975,1000,1225,3500,3975]) {
  const prefix=replay(packet(events(boundary)),model)
  assert.deepEqual(prefix,complete.slice(0, Math.floor(boundary/500)))
}
const hold = replay(packet(events(2000,true)),model)
assert(hold.every(([x,y,m])=>m==='stopped'&&x===0&&y===0))
for (const bad of [1,4,9]) {
  const hole = replay(packet(source.filter(([t,k]) => k!==bad||t<=1000||t>=2000)),model)
  assert.deepEqual(hole[2],[0,0,'missing'])
  assert.deepEqual(hole[3],[0,0,'missing'])
}
assert.throws(()=>replay(packet([[100,6,0,0,0]]),model))
assert.throws(()=>replay(packet([[100,1,0,0,0],[99,4,0,0,0]]),model))
assert.throws(()=>replay(packet([[100,1,0,NaN,0]]),model))
console.log("Replay clock boundaries, prefix causality, stationary, gaps and rejection passed")
