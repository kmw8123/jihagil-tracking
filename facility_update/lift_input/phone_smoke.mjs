// Transport contract with the actual frozen model, entirely synthetic phone readings.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {PhoneTicks} from '../../phone_ticks/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {connect} from './bridge.mjs'

const weights=readFileSync(process.argv[2])
const locked=JSON.parse(readFileSync(new URL('../../pace_transfer/portable.json',import.meta.url)))
assert.equal(createHash('sha256').update(weights).digest('hex'),locked.digest)
const pace=decode(weights)
function replay(sign,sensor,door){
  const ticks=new PhoneTicks(),adapter=connect(pace,0),prior=new Displacement(pace,0)
  let departure=0,brake=0
  for(let k=0;k<48;k++){
    const h=sign*Math.max(0,Math.min(4,(k-15)/3))
    const pulse=k===16||k===17?sign:k===26||k===27?-sign:0
    const channels={acc:[0,0,9.81+.7*pulse],gyro:[0,0,0],rotation:[0,0,0]}
    if(sensor)channels.baro=[100000*Math.exp(-h/8434.5)]
    for(let j=0;j<10;j++){
      const t=(k*10+j+1)*25_000_000
      for(const [channel,values] of Object.entries(channels))
        ticks.push({channel,values,t_ns:t,recv_ns:t})
    }
    const batch=ticks.step(ticks.dueNs)
    const ref=prior.step(batch)
    const out=adapter.step(batch,door?{[sign]:'sandbox'}:{})
    if(!ref){assert.equal(out,null);continue}
    assert.deepEqual(ref,out.original)
    assert.deepEqual(out.packets.walk.delta,ref.delta)
    assert.equal(out.packets.walk.ms,ref.ms-500)
    if(!door||!sensor){
      for(const p of Object.values(out.packets))assert.deepEqual(p.delta,ref.delta)
    }
    if(out.departure)departure=out.departure
    if(out.brake)brake=out.brake
  }
  ticks.close()
  assert.equal(departure,sensor?sign:0)
  assert.equal(brake,sensor?sign:0)
}
for(const sign of [1,-1])for(const sensor of [false,true])for(const door of [false,true])
  replay(sign,sensor,door)
