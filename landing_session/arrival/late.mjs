import {Landing} from '../landing.mjs'
import {Arrival} from './arrival.mjs'

// Take over only when even the most conservative remaining estimate reaches
// the top/bottom. The detector never sees the labelled test link or duration.
function delayed(d,packet,e){
  if(!d.pending||d.lost||!e.walking||!e.pressureReady||!d.candidates.length)return null
  const c=d.candidates.reduce((a,b)=>a.along<=b.along?a:b)
  const link=c.link
  if(link.kind!=='stairs'||link.provenance==='inferred'||link.simulationOnly||!link.directionKnown||
    c.path.length!==1||!c.active||!c.walking||!c.entered||
    d.candidates.some(v=>v.link!==link))return null
  const axis=c.path[0],left=c.run-c.along
  const forward=packet.delta[0]*axis.x+packet.delta[1]*axis.z
  if(left>1.2||Math.hypot(c.p[0]-link.to.point[0],c.p[2]-link.to.point[2])>1.2||
    c.along<.65*c.run||forward<=left||c.sign*(e.heightM-c.y)<.5*Math.abs(c.dy))return null
  const detector=new Landing(d.config,{policy:d.policy,stride:false})
  // Past calibration is embedded in p and along. The new terminal constraint
  // must neither modify the original calibration state nor apply it twice.
  const copy={...c,p:c.p.slice(),settle:c.settle.slice(),calibration:undefined}
  Object.assign(detector,{last:d.last,time:d.time,base:d.base,previous:{...d.previous},
    pending:true,recent:d.recent.slice(),candidates:[copy]})
  return {detector,axis,copy,link,since:e.seconds,excess:0,tail:[],released:false}
}
export class LastArrival extends Arrival{
  step(at,packet,e){
    const d=this.main
    if(!this.attempted){
      this.branch=delayed(d,packet,e)
      if(this.branch)this.attempts++
    }
    const before=this.branch?.copy,earlier=d.candidates
    this.attempted=true
    const r=super.step(at,packet,e)
    if(!this.branch&&!d.lost&&d.pending&&this.attempts===0)this.attempted=false
    if(r.state==='arrived'||r.state==='plane')this.attempts=0
    if(r.state!=='arrived'||r.link.kind!=='stairs')return r
    const c=r.recoveredEnd?before:earlier.find(v=>v.link===r.link)
    if(!c||Math.abs(e.heightM-c.y-c.dy)>.5*Math.max(.65,Math.min(1.5,.15*Math.abs(c.dy)))){
      // Reject a partial climb. No snap to the old floor or implied return trip.
      this.main.lost=true
      return {state:'unknown'}
    }
    return r
  }
}
