// In-memory paired interventions on identical 250 ms inputs. No live file edits.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {decode} from '../../stride_bridge/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'

const m=decode(readFileSync(process.argv[2]))
const baseline=new Displacement(m,0)
const policies={
  raw:{},
  stop:{stop:true},
  capped:{stop:true,cap:true},
  bounded:{stop:true,cap:true,floor:true},
  full:{stop:true,cap:true,floor:true,smooth:true},
  noFloor:{stop:true,cap:true,smooth:true},
  noStop:{cap:true,floor:true,smooth:true},
  noCap:{stop:true,floor:true,smooth:true}
}
const keys=Object.keys(policies)
const output={},momentum={},previous={}
for(const k of keys){output[k]=[];momentum[k]=1.1}
const input=readFileSync(0)
assert(input.length>0 && input.length%40===0)
const batch=t=>({seconds:t/1000,accel:[],gyro:[],gravity:[]})
let until=250,b=batch(until),prev=-1
let motion,imu
const stream=baseline.stream.step.bind(baseline.stream)
const pace=baseline.pace.step.bind(baseline.pace)
baseline.stream.step=(...args)=>imu=stream(...args)
baseline.pace.step=(...args)=>motion=pace(...args)
function flush(){
  const actual=baseline.step(b)
  const {raw,status}=motion
  const {heading,ok}=imu
  assert.equal(ok,status!=='missing')
  for(const k of keys){
    const p=policies[k]
    let speed=0
    const stopped=p.stop && status==='stopped'
    if(ok && !stopped){
      speed=raw
      if(p.cap)speed=Math.min(1.85,speed)
      if(p.floor)speed=Math.max(.45,speed)
      if(p.smooth)speed=momentum[k]=.8*momentum[k]+.2*speed
    }
    if(k==='full')assert.equal(speed,motion.speed)
    const x=ok?.25*speed*Math.cos(heading):0
    const y=ok?.25*speed*Math.sin(heading):0
    if(!actual){
      previous[k]={x,y,ok}
    }else{
      const a=previous[k], good=ok&&a.ok
      const dx=good?a.x+x:0, dy=good?a.y+y:0
      const state=good?((a.x!==0||a.y!==0||!stopped)?'moving':'stopped'):'missing'
      if(k==='full'){
        assert.equal(dx,actual.delta[0]);assert.equal(dy,actual.delta[1])
        assert.equal(state,actual.motion)
      }
      output[k].push([dx,dy,state])
    }
  }
  until+=250
  b=batch(until)
}
const channel={1:'accel',4:'gyro',9:'gravity'}
for(let i=0;i<input.length;i+=40){
  const t=input.readDoubleLE(i),key=channel[input.readDoubleLE(i+8)]
  assert(Number.isSafeInteger(t)&&t>=0&&t>=prev&&key)
  while(t>until)flush()
  b[key].push([t/1000,...[16,24,32].map(j=>input.readDoubleLE(i+j))])
  prev=t
}
if(prev===until)flush()
process.stdout.write(JSON.stringify(output))
