// Research only. Do not infer a landing or create a new connector from a destination.
import {MapLift,LiveObservation} from './adapter.mjs'
import {loadLift} from '../lift_causal/portable.mjs'
import {levelCode,gap} from '../station_system/tracking.mjs'

const finite=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
const local=p=>[p[0],0,p[1]]
const direction=l=>Math.sign(levelCode(l.to.floor)-levelCode(l.from.floor))
const check=value=>{if(!value)throw new RangeError('Invalid alignment state')}

function compatible(link,s,p,q){
  return link.id===s.id && link.paid===s.paid && link.from.floor===s.floor &&
    gap(link.from.point,s.point)<=1.2 && link.approachable(s) &&
    direction(link)*(link.to.point[1]-link.from.point[1])>0 &&
    levelCode(link.to.floor)===p[2] && p[2]===q[2] &&
    gap(link.to.point,local(p))<=2 && gap(link.to.point,local(q))<=2
}

export class AlignedMapLift {
  constructor(links,source,mode='guarded'){
    check(mode==='guarded'||mode==='retain')
    this.mode=mode
    this.source=source
    this.base=new MapLift(links,{update(ms,batch){return batch.events}})
    this.last=-1
    this.lastFix=-1
    this.held=null
    this.failed=false
  }
  clear(){
    this.base.reset()
    this.held=null
  }
  advance(s,ms,sensorMs,p,batch={}){
    check(!this.failed)
    try{
      return this.step(s,ms,sensorMs,p,batch)
    }catch(error){
      this.clear()
      this.failed=true
      throw error
    }
  }
  step(s,ms,sensorMs,p,batch){
    check(Number.isSafeInteger(ms)&&ms>=0&&(this.last===-1||this.last+500===ms))
    this.last=ms
    const events=this.source.update(ms,batch)
    check(Array.isArray(events))
    const clock=Number.isSafeInteger(sensorMs)&&sensorMs>=0&&sensorMs<=ms&&
      ms-sensorMs<=501&&sensorMs>this.lastFix
    const valid=clock&&finite(p)
    if(clock)this.lastFix=sensorMs
    const bridge=this.base.bridge
    const armed=this.base.armed??bridge.armed
    if(!valid||new Set(events.map(e=>e.direction)).size>1){
      this.clear()
      return this.base.advance(s,ms,null,null,{events})
    }
    if(this.mode==='guarded'&&armed&&ms-armed.ms>=2000&&
       !bridge.confirmed&&!this.base.confirmed&&!events.length)this.clear()
    const fix=batch.independent
    const independent=fix?.source==='external-position'&&fix.ms===sensorMs&&finite(fix.position)
    const freshPrior=bridge.prior&&ms-bridge.prior.ms===500&&sensorMs>bridge.prior.sensorMs
    // An earlier independent landing can preserve a single previously observed
    // origin. It cannot itself arm the bridge, change a floor or extend the timer.
    if(this.held){
      const h=this.held
      if(ms-h.since>2000||!independent||!compatible(h.link,s,p,fix.position)){
        this.held=null
      }else if(events.length){
        if(events[0].direction===direction(h.link))bridge.prior=h.prior
        this.held=null
      }
    }else if(!armed&&!events.length&&freshPrior&&independent&&p[2]!==levelCode(s.floor)){
      const candidates=bridge.prior.links.filter(l=>compatible(l,s,p,fix.position))
      if(candidates.length===1){
        const link=candidates[0]
        this.held={since:ms,link,prior:{...bridge.prior,links:[link]}}
      }
    }
    const result=this.base.advance(s,ms,sensorMs,p,{events,independent:fix})
    if(result||bridge.armed||this.base.armed)this.held=null
    return result
  }
}

export async function loadAlignedLift(inertialBytes,pressureBytes){
  const models=await loadLift(inertialBytes,pressureBytes)
  return Object.freeze({newSession(links,mode){
    return new AlignedMapLift(links,new LiveObservation(models.newSession()),mode)
  }})
}
