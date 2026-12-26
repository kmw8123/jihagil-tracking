import {DoorPressure} from './live.mjs'
import {loadLift} from '../lift_causal/portable.mjs'

// Short enrolment is optional. The release still requires five stable observations.
export class ShortStart extends DoorPressure{
 update(u,p){
  const answer=super.update(u,p)
  if(!answer&&this.base===null&&!p.direction&&this.history.length>=3){
    const tail=this.history.slice(-3).sort((a,b)=>a-b)
    if(tail[2]-tail[0]<=.4)this.base=tail[1]
  }
  return answer
 }
}

export function packet(ms,pressure,alarms){
 const valid=pressure.filter(([t])=>1000*t>ms-500&&1000*t<=ms)
 const values=valid.map(r=>r[1]).sort((a,b)=>a-b)
 const n=values.length
 const ambiguities=new Set(alarms.map(e=>e.direction))
 const direction=ambiguities.size===0?0:ambiguities.size===1?alarms[0].direction:null
 return {ms,direction,sensorMs:n?Math.min(ms,Math.ceil(1000*valid.at(-1)[0])):null,
  hPa:n ? .5*(values[Math.floor((n-1)/2)]+values[Math.floor(n/2)]):null}
}

export class LiftHypothesis{
 constructor(model,links){
   this.detector=model.newSession()
   this.state=new ShortStart(links)
 }
 step(unit,ms,signals){
   const {acc=[],gyro=[],pressure=[]}=signals
   if(Object.keys(signals).some(k=>!['acc','gyro','pressure'].includes(k)))throw RangeError('Unexpected navigation input')
   const alarms=this.detector.update(ms,{acc,gyro,pressure})
   return this.state.update(unit,packet(ms,pressure,alarms))
 }
}

export async function loadDoorCandidate(inertial,barometer){
 const model=await loadLift(inertial,barometer)
 return {newSession:links=>new LiftHypothesis(model,links)}
}
