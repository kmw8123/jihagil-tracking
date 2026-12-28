import {SlopeMotion} from './speed.mjs'

// Observe only the previously published causal map decision. Never read a target
// link, true path, test duration, next pressure measurement, or destination.
export function allowance({e,result,candidates}){
  if(result.state!=='pending'||e.walking!==true||!e.pressureReady||
     !Number.isFinite(e.heightM)||!candidates.length)return null
  const c=candidates.find(v=>!v.calibration)
  if(!c||c.link.kind!=='stairs'||!c.active||!c.entered||c.path.length!==1||
     c.link.simulationOnly||!c.link.directionKnown||c.link.provenance==='inferred'||
     !c.dy||e.direction!==c.sign)return null
  if(candidates.some(v=>v.link!==c.link||v.calibration?.factor<1||v.calibration?.previous!=null))return null
  const height=(e.heightM-c.y)/c.dy
  if(!(height>0&&height<1))return null
  const margin=c.along-height*c.run-1.2
  return margin>0?{margin,x:c.path[0].x,z:c.path[0].z,ms:e.seconds*1000}:null
}

export class ContextMotion{
  constructor(sensor,weights,bounded=false){
    this.bounded=bounded
    this.original=null
    this.proposal=new SlopeMotion({step:b=>(this.original=sensor.step(b))},weights)
    this.next=null
    this.changes=0
    this.removed=0
  }
  observe(row){this.next=allowance(row)}
  step(batch){
    const q=this.proposal.step(batch)
    if(!q)return null
    const a=this.next
    this.next=null
    const p=this.original
    if(!a||p===q||p.motion!=='moving'||p.ms-a.ms!==500)return p
    const [dx,dz]=p.delta
    if(dx*a.x+dz*a.z<=0)return p
    const length=Math.hypot(dx,dz)
    const learned=length-Math.hypot(...q.delta)
    if(!(learned>1e-8))return p
    // The geometric arm limits forward movement to the measured excess.
    // Never move backwards to repay a past overshoot.
    const loss=this.bounded?Math.min(length,a.margin*length/(dx*a.x+dz*a.z)):Math.min(a.margin,learned)
    if(!(loss>1e-8))return p
    this.changes++
    this.removed+=loss
    return {...p,delta:p.delta.map(v=>v*(1-loss/length))}
  }
}
