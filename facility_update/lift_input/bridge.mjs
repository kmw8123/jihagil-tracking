// Bridge the existing quarter-second phone tick producer to the graph API.
// No output from this module commits a floor or rewinds any previous frame.
import {Axis} from '../../app_stream/axis.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'
import {register} from '../brake_branch/gate.mjs'
import {LiftInput} from './input.mjs'

function median(rows,min=1){
  if(rows.length<min)return null
  const a=rows.slice().sort((x,y)=>x-y)
  return .5*(a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])
}

export function observed({seconds,accel=[],gyro=[],pressure=[]}){
  const valid=([t,...x],width)=>x.length===width&&x.every(Number.isFinite)&&
    Number.isFinite(t)&&t>=0&&(seconds===.25||t>seconds-.25)&&t<=seconds
  if(!accel.every(x=>valid(x,3))||!gyro.every(x=>valid(x,3))||
     !pressure.every(x=>valid(x,1)))throw Error('Out-of-window sample')
  const magnitude=a=>a.map(([,x,y,z])=>Math.hypot(x,y,z))
  const v=magnitude(accel)
  const mean=v.reduce((a,b)=>a+b,0)/Math.max(1,v.length)
  const sd=Math.sqrt(v.reduce((s,x)=>s+(x-mean)**2,0)/Math.max(1,v.length))
  return [median(v,2),sd,median(magnitude(gyro),2),median(pressure.map(x=>x[1]))]
}

// Call when the independent map beam is at a possible elevator approach.
// Keep the returned permits only as long as the hypothesis remains valid.
export function admit(tracker,heading){
  if(!tracker?.graph||!tracker.beam?.length||!tracker.h?.length)return {}
  return register(tracker.graph,tracker.beam,heading,tracker.h.at(-1)).permits
}

export class PhoneAdapter {
  constructor(motion,axis=new Axis()){
    this.motion=motion
    this.axis=axis
    this.live=new LiftInput()
    this.bins=[]
  }
  step(batch,permits={}){
    const bin=observed(batch)
    this.bins.push(bin)
    const frame=this.motion.step(batch)
    const axis=this.axis.update(batch)
    if(!frame&&!axis&&this.bins.length===1)return null
    if(this.bins.length!==2||!frame||!axis||frame.ms!==1000*batch.seconds)
      throw Error('Different adapter clocks')
    const bins=this.bins
    this.bins=[]
    const pressure=frame.pressure==null?null:(bins[1][3]??bins[0][3])
    const result=this.live.step({...frame,axis,bins,pressure},permits)
    return {...result,original:frame}
  }
}

export const connect=(pace,heading)=>new PhoneAdapter(new Displacement(pace,heading))
