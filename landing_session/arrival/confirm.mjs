import {LastArrival} from './late.mjs'

// Keep the main clock monotone when the floor decision is deferred. Do not
// insert additional steps into Landing's history or replay the phone feed.
export class Confirmation extends LastArrival{
  step(at,packet,e){
    const prior=this.main.candidates
    const branch=this.branch?.copy
    const history=this.samples??=[]
    const fresh=packet.motion!=='missing'&&e.updated&&e.pressureReady&&Number.isFinite(e.heightM)&&
      Number.isFinite(e.baseSeconds)&&Number.isFinite(e.pressureSeconds)&&
      e.pressureSeconds<=e.seconds&&e.pressureSeconds>e.seconds-.5
    if(!fresh||this.base!==e.baseSeconds||this.time>=e.pressureSeconds)history.length=0
    this.base=e.baseSeconds;this.time=e.pressureSeconds
    if(fresh)history.push(e.heightM)
    if(history.length>5)history.shift()
    const stable=history.length===5&&Math.max(...history)-Math.min(...history)<=.35&&
      Math.abs(history[4]-history[0])<=.12&&Math.abs(history[4]-history[2])<=.12
    if(!this.wait){
      const r=super.step(at,packet,e)
      if(r.state!=='arrived'||r.link.kind!=='stairs'||stable)return r
      const c=r.recoveredEnd?branch:prior.find(v=>v.link===r.link)
      if(!c||!fresh)return this.abort()
      this.wait={r,y:c.y+c.dy,dy:c.dy,base:e.baseSeconds,since:e.seconds,tail:[...(r.tail??[])]}
      return {state:'pending'}
    }
    if(packet.ms!==1000*e.seconds||e.seconds!==this.main.last+.5)throw Error('Broken confirmation clock')
    this.main.last=e.seconds
    const w=this.wait
    if(!fresh||history.length<2||w.base!==this.base||e.seconds-w.since>3||
      e.direction===-Math.sign(w.dy)||Math.abs(e.heightM-w.y)>.5*Math.max(.65,Math.min(1.5,.15*Math.abs(w.dy)))||
      !packet.delta.every(Number.isFinite)||Math.hypot(...packet.delta)>1.5||
      at.floor!==w.r.link.from.floor||at.paid!==w.r.link.from.paid||
      (at.afterPaid!==undefined&&at.afterPaid!==at.paid))return this.abort()
    w.tail.push(packet.delta.slice())
    if(!stable)return {state:'pending'}
    this.wait=null
    return {...w.r,tail:w.tail,confirmedAfter:e.seconds-w.since}
  }
  abort(){
    this.wait=null
    this.main.lost=true
    return {state:'unknown'}
  }
}
