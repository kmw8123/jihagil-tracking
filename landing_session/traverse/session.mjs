import {decorate,exitUnit} from '../arrival/session.mjs'
import {ContextMotion} from '../velocity/context.mjs'
import {stationaryDisplay,decorate as baseline} from '../walk.mjs'

// Sensor inputs only. The cached and live paths share the same adapter.
export function attach(walk,s,cfg,feed,{Detector,coef,observe,...args}){
  const options={policy:'bothEnds',stride:true,...args}
  if(!Detector)return baseline(walk,s,cfg,feed,{...options,observe})
  const control=walk.sensor=new ContextMotion(walk.sensor,coef,true)
  let rejoin=null
  const session=decorate(walk,s,cfg,feed,{...options,Detector,observe(row){
    control.observe(row)
    if(row.result.state==='returned')rejoin=row.result.end
    observe?.(row)
  }})
  return {close:()=>session.close(),step(batch){
    const row=session.step(batch)
    if(!rejoin)return row
    const end=rejoin
    rejoin=null
    if(!row||row.motion==='missing')throw Error('No motion sample for return')
    const unit=walk.unit=exitUnit(walk.station,end,cfg)
    walk.xy=[unit.point[0],unit.point[2]]
    walk.tracker=stationaryDisplay(s.weights,unit,row.ms+500)
    const {station,ms,sensorMs,motion}=row
    return {station,ms,sensorMs,motion,status:'mapped',floor:unit.floor,paid:unit.paid,
      step:null,point:unit.point.slice(),fieldVerified:false,rejoined:true}
  }}
}
