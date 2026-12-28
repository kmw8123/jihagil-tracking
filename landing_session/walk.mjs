import {Landing} from './landing.mjs'
import {Locomotion} from './locomotion.mjs'
import {MapDisplay,levelCode} from '../station_system/tracking.mjs'
import {planarUnit} from '../app_stream/receiver.mjs'

// A temporal target can lag behind a wall by metres. Once the handset
// stops, consuming that backlog must not move the walker or cross a gate.
// Keep publishing the estimator clock so a later step is not backdated.
export function stationaryDisplay(weights,unit,start){
  let held=false
  const display=new MapDisplay(weights,{
    id:unit.id,get point(){return unit.point},get floor(){return unit.floor},get paid(){return unit.paid},
    accepts:l=>unit.accepts(l),move:(x,z)=>!held&&unit.move(x,z)
  },start)
  return {get index(){return display.index},step(frame){
    held=frame.delta.every(v=>v===0)
    return display.step(frame)
  }}
}

// Non-displayed planar continuation while a connector is being evaluated.
// Rebase only on the landing. Retain phone clocks, velocity, heading, barometer.
export function decorate(walk,{weights},config,vertical,options={}){
  if(walk.height||walk.tracker.index!==0)throw Error('Expected a new mobile planar walk')
  walk.tracker=stationaryDisplay(weights,walk.unit,500)
  const detector=new Landing(config,{policy:options.policy,stride:options.stride})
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
      const local=config.open(end)
      if(local.paid()!==end.paid||Math.hypot(...local.point.map((v,i)=>v-end.point[i]))>.05)
        throw Error('Unexpected landing')
      const level={name:end.floor,code:levelCode(end.floor)}
      const unit=planarUnit(station,local.point,level,local)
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
