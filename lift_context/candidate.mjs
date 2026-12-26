import {gap,levelCode} from '../station_system/tracking.mjs'
import {packet,ShortStart} from '../door_pressure/runtime.mjs'
import {loadLift} from '../lift_causal/portable.mjs'
import {efficient} from '../door_pressure/efficient.mjs'

export function startingDoors(links,u){
 if(!u||!Array.isArray(u.point)||u.point.length!==3||!u.point.every(Number.isFinite))return []
 return links.filter(c=>c.id===u.id&&c.from.floor===u.floor&&c.paid===u.paid&&
   gap(c.from.point,u.point)<=1.2&&c.approachable(u)&&
   (c.to.point[1]-c.from.point[1])*(levelCode(c.to.floor)-levelCode(c.from.floor))>0)
}

export function resolveLanding(doors,d){
 if(![-1,1].includes(d))return null
 const options=doors.filter(c=>Math.sign(c.to.point[1]-c.from.point[1])===d)
 if(!options.length)return null
 const floors=new Set(options.map(c=>c.to.floor))
 if(floors.size!==1)return null
 const first=options[0]
 const unique=options.every(c=>gap(c.to.point,first.to.point)<.01)
 return {status:'hypothesis',evidence:'inertial',direction:d,station:first.id,
         floor:first.to.floor,point:unique?first.to.point.slice():null,fieldVerified:false}
}

export class InertialContext{
 constructor(links){
  this.links=links
  this.seen=false
  this.last=-Infinity
  this.reset()
 }
 reset(){
  this.eligible=new Map()
  this.hold=null
  this.sign=0
  return null
 }
 update(u,ms,direction,pressureReceived){
  if(!Number.isSafeInteger(ms)||ms<0||ms<=this.last)throw RangeError('Non-monotone clock')
  if(ms-this.last!==500)this.reset()
  this.last=ms
  if(pressureReceived!==false)this.seen=true
  if(this.seen||![-1,0,1].includes(direction))return this.reset()
  const doors=startingDoors(this.links,u)
  const held=this.eligible
  if(!doors.length)return this.reset()
  this.eligible=new Map(doors.map(c=>[c,held.get(c)??ms]))
  if(this.sign&&direction&&this.sign!==direction)return this.reset()
  if(this.hold){
    if(ms-this.hold.at>30000||!this.hold.doors.every(c=>this.eligible.has(c))||
       doors.length!==this.hold.doors.length)return this.reset()
    return null
  }
  if(!direction||doors.some(c=>ms-this.eligible.get(c)<1000))return null
  const result=resolveLanding(doors,direction)
  if(result){
    this.hold={at:ms,doors,result}
    this.sign=direction
  }
  return result
 }
}

export class ContextSession{
 constructor(links){
  this.pressure=new ShortStart(links)
  this.imu=new InertialContext(links)
 }
 update(u,event,received){
  const a=this.pressure.update(u,event)
  const b=this.imu.update(u,event.ms,event.direction,received||event.hPa!==null)
  if(a&&b)throw Error('Competing sensor decisions')
  return a?{...a,status:'hypothesis',evidence:'pressure'}:b
 }
}

export async function loadContext(accelerometerBytes,pressureBytes){
 const model=efficient(await loadLift(accelerometerBytes,pressureBytes))
 return Object.freeze({newSession(links){
  const detector=model.newSession(),state=new ContextSession(links)
  return {
   step(u,ms,signals){
    if(Object.keys(signals).some(k=>!['acc','gyro','pressure'].includes(k)))
     throw RangeError('Unexpected input')
    const {pressure=[]}=signals
    const alarms=detector.update(ms,signals)
    return state.update(u,packet(ms,pressure,alarms),pressure.length>0)
   },
   get pending(){return state.imu.hold?structuredClone(state.imu.hold.result):null}
  }
 }})
}
