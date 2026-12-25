import {RestartSync} from '../floor_sync/pause.mjs'
import {gap,levelCode} from '../station_system/tracking.mjs'

// Confirm only the already reached, physically connected surface. The reported
// target does not become the displayed floor before an actual boundary.
export class ObservedSurface extends RestartSync{
  step(sample){
    const s=this.surface,before=s.point,old=levelCode(s.floor)
    const last=this.leading
    const v=super.step(sample)
    this.leading=null
    if(v.status!=='level_pending'||!v.approach||s!==this.surface)return v
    const [x,z,f]=sample.base,[a,b]=sample.delta
    const since=last&&last.to===f&&last.from===old?last.since:sample.ms
    this.leading={from:old,to:f,since}
    if(!s.accepts(f)&&(!s.accepts(old)||sample.ms-since>=2000))return v
    const p=s.point
    const residual=Math.hypot(p[0]-x,p[2]-z)
    const drift=Math.hypot(p[0]-before[0]-a,p[2]-before[2]-b)
    if(!(gap(before,p)>.035&&residual<=.35&&drift<=.35&&sample.ms-sample.sensorMs<=500))return v
    return {...v,status:'mapped',floor:s.floor,point:[...p],paid:s.paid,
      residual,source:s.accepts(f)?'crossed':'approaching'}
  }
}
