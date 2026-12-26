import {features} from '../carry_pressure/portable.mjs'
import {loadLift} from '../lift_causal/portable.mjs'
import {LiftHypothesis} from './runtime.mjs'

// Direction-only adapter. It intentionally offers no per-frame activity label.
export class DirectionGate{
 constructor(model){
  this.model=model
  this.acc=[];this.gyro=[];this.pressure=[]
  this.time=null;this.previous=0
  this.calls=0;this.scored=0
 }
 update(ms,{acc=[],gyro=[],pressure=[]}={}){
  if(!Number.isSafeInteger(ms)||ms<0||(this.time!==null&&ms!==this.time+500))
   throw RangeError('Invalid receiver tick')
  const now=ms/1000
  const parts=[[this.acc,acc,4],[this.gyro,gyro,4],[this.pressure,pressure,2]]
  for(const [,rows,n] of parts){
   let last=-Infinity
   for(const row of rows){
    if(row.length!==n||!row.every(Number.isFinite)||row[0]<0||
         (this.time!==null&&row[0]<=this.time/1000)||row[0]<last||row[0]>now)
      throw RangeError('Out of range sensor packet')
    last=row[0]
   }
  }
  for(const [dest,data] of parts){
   for(const r of data)dest.push([...r])
   let k=0
   while(k<dest.length&&dest[k][0]<=now-12)k++
   if(k)dest.splice(0,k)
  }
  this.time=ms
  this.calls++
  const x=features([],[],this.pressure)
  let current=0
  if(x[24]===1&&Math.abs(x[25])>=1.5&&Math.sign(x[25])*x[35]>=.7&&
      this.acc.length&&now-this.acc.at(-1)[0]<=1&&now-this.pressure.at(-1)[0]<=1){
   this.scored++
   const {label}=this.model.predict(features(this.acc,this.gyro,this.pressure))
   const d=label==='ElevatorUp'?1:label==='ElevatorDown'?-1:0
   if(d===Math.sign(x[25]))current=d
  }
  const direction=this.previous===current?current:0
  this.previous=current
  return {ms,direction,deltaHeight:x[25]}
 }
}

export function efficient(model){
 return Object.freeze({newSession(){
  const s=model.newSession()
  s.press=new DirectionGate(s.press.model)
  return s
 }})
}

export async function loadEfficientCandidate(a,p){
 const model=efficient(await loadLift(a,p))
 return {newSession:links=>new LiftHypothesis(model,links)}
}
