import {Arrival} from './arrival.mjs'
import {Locomotion} from '../locomotion.mjs'
import {stationaryDisplay} from '../walk.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {planarUnit} from '../../app_stream/receiver.mjs'

// Open a separate surface for each attempt. A rejected prefix must have no
// side effects on the real walk, including its fare state.
export function exitUnit(station,end,config,tail=[]){
  const local=config.open(end)
  if(local.paid()!==end.paid||Math.hypot(...local.point.map((v,i)=>v-end.point[i]))>.05)
    throw Error('Unexpected landing')
  const level={name:end.floor,code:levelCode(end.floor)}
  const unit=planarUnit(station,local.point,level,local)
  for(const [dx,dz] of tail){
    const n=Math.ceil(Math.hypot(dx,dz)/.1)
    for(let i=0;i<n;i++){
      const before=unit.point
      if(!unit.move(dx/n,dz/n)||unit.paid!==end.paid||
         Math.hypot(unit.point[0]-before[0]-dx/n,unit.point[2]-before[2]-dz/n)>.015||
         Math.abs(unit.point[1]-before[1])>.15||Math.abs(unit.point[1]-end.point[1])>.3)return null
    }
  }
  return unit
}

// This adapter mirrors walk.mjs while the original is pinned for comparison.
export function decorate(walk,{weights},config,vertical,options={}){
  if(walk.height||walk.tracker.index!==0)throw Error('Expected a new mobile planar walk')
  walk.tracker=stationaryDisplay(weights,walk.unit,500)
  const Detector=options.Detector??Arrival
  const detector=new Detector(config,{policy:options.policy,stride:options.stride})
  const classifier=options.locomotion?new Locomotion(options.locomotion):null
  const feed=vertical.newSession()
  let usable=true
  return {
    close:()=>feed.close(),
    step({station,...samples}){
      if(station!==walk.station)throw Error('Station mismatch')
      const at={floor:walk.unit.floor,paid:walk.unit.paid,point:walk.unit.point.slice(),usable}
      const xy=walk.xy
      const e=feed.update(samples)
      if(classifier)e.walking=classifier.update(samples)
      if(options.axis)e.axis=options.axis.update(samples)
      const row=walk.step({station,...samples})
      if(!row)return null
      const {ms,sensorMs,motion}=row
      const delta=walk.xy.map((v,i)=>v-xy[i])
      const result=detector.step({...at,afterPaid:walk.unit.paid},{ms,motion,delta},e)
      if(options.observe)options.observe({ms,delta,e,result,candidates:detector.candidates})
      usable=row.status==='mapped'
      if(motion==='missing'||result.state==='plane')return row
      const current={station,ms,sensorMs,motion,step:0,fieldVerified:false}
      if(result.state!=='arrived')
        return {...current,status:result.state==='unknown'?'unresolved':'level_pending',reason:result.state}
      const {end,link}=result
      let unit=result.tail?exitUnit(station,end,config,result.tail):null
      const restored=!!unit
      if(!unit)unit=exitUnit(station,end,config)
      if(result.recoveredEnd)Object.assign(current,{recoveredEnd:true,restored,
        carryM:restored?Math.hypot(unit.point[0]-end.point[0],unit.point[2]-end.point[2]):0})
      walk.unit=unit
      walk.xy=[unit.point[0],unit.point[2]]
      walk.tracker=stationaryDisplay(weights,unit,ms+500)
      usable=true
      return {...current,status:'mapped',floor:unit.floor,point:unit.point.slice(),paid:unit.paid,
        step:null,landingCorrectionM:result.correctionM,transition:link.kind,resolvedConflict:result.resolvedConflict,shortened:result.shortened,
        shaftHold:result.shaftHold,provenance:link.provenance,operationVerified:false}
    }
  }
}
