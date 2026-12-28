import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {createInterface} from 'node:readline'
import {PhoneTicks} from '../../phone_ticks/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {Axis} from '../../app_stream/axis.mjs'

const source = readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(source).digest('hex'),
   JSON.parse(readFileSync(new URL('../../pace_transfer/portable.json',import.meta.url))).digest)
const pace = decode(source)
class Observe extends Axis {
  clear(){
    if(this.tick && this.valid && this.count && this.nGyro){
      const mean=this.vertical/this.count
      this.stats=[mean, Math.sqrt(this.lateral2/this.count), Math.sqrt(this.rotation2/this.nGyro),
        Math.sqrt(Math.max(0,this.vertical2/this.count-mean*mean))]
    } else this.stats=null
    super.clear()
  }
}
const kinds={1:'acc',4:'gyro',11:'rotation'}
let phone, model, axis, frames, end, events
function step(){
  const batch=phone.step(phone.dueNs)
  const drift=model.step(batch), pulse=axis.update(batch)
  assert.equal(!!drift,Number.isInteger(batch.seconds*2))
  assert.equal(!!drift,!!pulse)
  if(!drift)return
  const {quiet,signed}=pulse
  const [m,h,g,s]=axis.stats??[]
  assert.equal(quiet,!!axis.stats && h<=.25 && g<=.15 && s<=.25)
  assert.equal(signed,quiet&&Math.abs(m)>=.18?Math.sign(m):0)
  assert(drift.motion==='moving' || Math.hypot(...drift.delta)===0)
  frames.push([batch.seconds,drift.motion,...drift.delta,quiet,signed,axis.stats])
}
for await(const line of createInterface({input:process.stdin})){
  if(line==='start'){
    phone=new PhoneTicks({delayNs:10e6})
    model=new Displacement(pace,0)
    axis=new Observe()
    frames=[];end=events=0
  }else if(line==='end'){
    while(phone.dueNs<=end)step()
    console.log(JSON.stringify({frames,events,late:phone.counts.late}))
    phone.close()
  }else{
    const data=Buffer.from(line,'base64')
    assert.equal(data.length%48,0)
    for(let i=0;i<data.length;i+=48){
      const t=data.readDoubleLE(i), recv=data.readDoubleLE(i+8), kind=data.readDoubleLE(i+16)
      assert(recv>=end&&t<=recv)
      while(phone.dueNs<recv)step()
      const values=[24,32,40].map(j=>data.readDoubleLE(i+j))
      phone.push({channel:kinds[kind],t_ns:t,recv_ns:recv,values})
      end=recv;events++
    }
  }
}
