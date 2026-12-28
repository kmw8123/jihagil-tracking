import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
import {gravityFromRotation} from '../../phone_ticks/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {SlopeMotion} from './speed.mjs'
const data=readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(data).digest('hex'),JSON.parse(readFileSync(new URL('../../pace_transfer/portable.json',import.meta.url))).digest)
const pace=decode(data)
const weights=process.argv[3]?JSON.parse(readFileSync(process.argv[3])):{version:1,reduce:[0,0]}
function replay(bytes){
  const engine=new SlopeMotion(new Displacement(pace,0),weights)
  let t=1,prev=-1
  const make=()=>({seconds:t*.25,accel:[],gyro:[],gravity:[],pressure:[]})
  let b=make()
  const out=[]
  function tick(){
    const q=engine.step(b)
    if(q)out.push([...q.delta,...engine.features,Number(q.motion!=='missing')])
    t++;b=make()
  }
  assert.equal(bytes.length%40,0)
  for(let i=0;i<bytes.length;i+=40){
    const s=bytes.readDoubleLE(i),k=bytes.readDoubleLE(i+8)
    assert(Number.isFinite(s)&&s>=prev&&s>=0)
    prev=s
    while(s>b.seconds)tick()
    const x=[16,24,32].map(j=>bytes.readDoubleLE(i+j))
    if(k===6)b.pressure.push([s,x[0]])
    else if(k===11)b.gravity.push([s,...gravityFromRotation(x)])
    else if(k===1||k===4)b[k===1?'accel':'gyro'].push([s,...x])
    else throw Error('Unexpected channel')
  }
  if(prev===b.seconds)tick()
  return out
}
for await(const line of createInterface({input:process.stdin})){
  console.log(JSON.stringify(replay(Buffer.from(line,'base64'))))
}
