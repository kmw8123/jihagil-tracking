// Keep pressure heights and direction-only hypotheses physically distinct.
import {LiftSession} from '../lift_link/bridge.mjs'
import {loadLift} from '../lift_causal/portable.mjs'
import {gap,levelCode} from '../station_system/tracking.mjs'

function need(ok){ if(!ok)throw new RangeError('Invalid lift map packet') }
const finite3=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)

export class LiveObservation {
  constructor(live){
    // Capture the accepted value from the very same pressure update, not an
    // additional prediction or a floor-height estimate. The session is private.
    this.live=live
    const detector=live.press
    this.measurement=null
    live.press={
      get pressure(){return detector.pressure},
      update:(ms,frame)=>this.measurement=detector.update(ms,frame)
    }
  }
  update(ms,batch){
    this.measurement=null
    const events=this.live.update(ms,batch)
    const obs=this.measurement
    need(obs?.ms===ms && events.every(e=>e.deliveredMs===ms))
    if(obs.direction)need(events.some(e=>e.direction===obs.direction))
    let used=false
    return events.map(e=>{
      let height=null
      if(!used && obs.direction===e.direction && Math.abs(e.decisionTime-ms/1000)<1.e-6){
        height=obs.deltaHeight
        used=true
      }
      return {direction:e.direction,height}
    })
  }
}


export async function loadMapLift(inertialBytes,pressureBytes){
  const models=await loadLift(inertialBytes,pressureBytes)
  return Object.freeze({newSession(links){
    return new MapLift(links,new LiveObservation(models.newSession()))
  }})
}


export class MapLift {
  constructor(links,source){
    this.source=source
    this.bridge=new LiftSession(links,{update(ms,event){return event}})
    this.last=-Infinity
    this.reset()
  }
  reset(){
    this.bridge.clear()
    this.armed=null
    this.confirmed=null
  }
  advance(surface,ms,sensorMs,position,batch={}){
    need(Number.isSafeInteger(ms)&&ms>=0&&(!Number.isFinite(this.last)||ms===this.last+500))
    this.last=ms
    const events=this.source.update(ms,batch)
    need(Array.isArray(events)&&events.every(e=>[-1,1].includes(e.direction)&&
      (e.height===null || (Number.isFinite(e.height)&&e.height*e.direction>=1.5))))
    if(!finite3(position)||!Number.isSafeInteger(sensorMs)||sensorMs<0||ms-sensorMs>501||
        sensorMs>ms||new Set(events.map(e=>e.direction)).size>1){
      this.reset()
      return null
    }
    const measured=events.find(e=>e.height!==null)
    const direction=events[0]?.direction??0
    const prior=this.bridge.prior
    const nearby=link=>surface.id===link.id&&surface.floor===link.from.floor&&
      surface.paid===link.paid&&gap(surface.point,link.from.point)<=1.2
    if(this.armed&&(ms-this.armed.ms>4000||!this.armed.choices.some(nearby))){
      this.armed=null
      this.confirmed=null
    }
    if(direction&&[this.bridge.armed,this.armed].some(r=>r&&r.direction!==direction)){
      this.reset()
      return null
    }
    // Direction alone is never promoted to a nonzero physical height.
    const result=this.bridge.advance(surface,ms,sensorMs,position,
       {ms,direction,deltaHeight:measured?.height??null})
    if(result||this.bridge.armed){
      this.armed=null
      this.confirmed=null
      return result
    }
    if(ms-this.bridge.lastArrival<3000)return null
    if(direction&&!measured){
      if(!this.armed && prior && ms-prior.ms<=4000 && sensorMs>prior.sensorMs){
        const choices=prior.links.filter(l=>nearby(l) && l.approachable(surface) &&
          (l.to.point[1]-l.from.point[1])*direction>0 &&
          (levelCode(l.to.floor)-levelCode(l.from.floor))*direction>0)
        if(choices.length){
          this.armed={ms,sensorMs,direction,choices}
          this.bridge.prior=null
        }
      }else if(this.armed&&sensorMs>this.armed.sensorMs){
        this.armed.ms=ms
        this.armed.sensorMs=sensorMs
      }
    }
    if(!this.armed)return null
    // Extra fix must come from an independent positioning channel. No route,
    // target floor or lift classifier is accepted as a second measurement.
    const fix=batch.independent
    if(fix?.source!=='external-position'||fix.ms!==sensorMs||!finite3(fix.position)||
        fix.position[2]!==position[2]){
      this.confirmed=null
      return null
    }
    const local=p=>[p[0],0,p[1]]
    const candidates=this.armed.choices.filter(l=>nearby(l)&&l.approachable(surface)&&
        levelCode(l.to.floor)===position[2]&&gap(local(position),l.to.point)<=2&&
        gap(local(fix.position),l.to.point)<=2)
    if(candidates.length!==1){
      this.confirmed=null
      return null
    }
    const link=candidates[0],prev=this.confirmed
    const count=prev&&prev.link===link&&ms-prev.ms===500&&sensorMs>prev.sensorMs?prev.count+1:1
    this.confirmed={link,ms,sensorMs,count}
    if(count<3)return null
    const dest=link.arrival(surface)
    this.reset()
    if(!dest||dest.id!==surface.id||dest.floor!==link.to.floor||dest.paid!==surface.paid||
        !finite3(dest.point)||gap(dest.point,link.to.point)>.25)return null
    this.bridge.lastArrival=ms
    return dest
  }
}
