import {PhoneTicks} from '../phone_ticks/live.mjs'
import {WalkSession} from '../imu_bridge/live.mjs'

// Keep the publication clock separate from physical sensor time. A caller
// delivers all callbacks at a deadline before calling flush for that time.
export class DeviceWalk {
 constructor({station,session,delayNs=0}){
   if(!station||session?.unit?.id!==station)throw RangeError('Unknown starting station')
   this.station=station
   this.walk=new WalkSession(session)
   this.phone=new PhoneTicks({delayNs})
   this.clock=0
   this.sealed=-1
 }
 validate(ns){
   if(!Number.isSafeInteger(ns)||ns<this.clock)throw RangeError('Reversed receiver clock')
   if(ns-this.clock>30e9)throw RangeError('Long interruption, initialise a new walk')
 }
 emit(target,inclusive){
   const results=[]
   while(this.phone.dueNs<target||(inclusive&&this.phone.dueNs===target)){
     const receivedNs=this.phone.dueNs
     const row=this.walk.step({station:this.station,...this.phone.step(receivedNs)})
     if(row)results.push({...row,receivedNs})
   }
   return results
 }
 push(event){
   if(event.station!==this.station||!Number.isSafeInteger(event.t_ns)||event.t_ns<0||
     event.t_ns>event.recv_ns||event.recv_ns<=this.sealed)
       throw new RangeError('Unexpected station, clock or closed frame')
   this.validate(event.recv_ns)
   const out=this.emit(event.recv_ns,false)
   this.phone.push(event)
   this.clock=event.recv_ns
   return out
 }
 flush(ns){
   this.validate(ns)
   const out=this.emit(ns,true)
   this.clock=ns
   this.sealed=ns
   return out
 }
 close(){this.phone.close()}
}
