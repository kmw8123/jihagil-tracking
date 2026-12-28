import {Traversal} from './traversal.mjs'
import {exitUnit} from '../arrival/session.mjs'

// The logistic walk flag is based on the previous four seconds. A three
// second stretch of level walking can be over when that decision arrives.
// Keep only a collision-checked prefix; never synthesize steps at rest.
export class DelayedWalk extends Traversal{
  step(at,p,e){
    const a=this.trace
    const r=super.step(at,p,e)
    if(r.state!=='pending'||!a?.held||this.trace!==a||a.retreat>0||
        a.reverse||!a.heights.every(h=>Math.abs(h-a.peak)<=.35)){
      this.buffer=null
      return r
    }
    if(a.tail.length){
      const unit=exitUnit(this.cfg.key,a.held.end,this.cfg,a.tail)
      const b=a.held.end.point
      const covered=unit&&Math.hypot(unit.point[0]-b[0],unit.point[2]-b[2])>=1.2
      this.buffer=covered?{steps:a.tail.slice(),end:e.seconds}:null
      return r
    }
    const q=this.buffer
    if(!q)return r
    if(e.seconds-q.end>=4||!e.axis?.quiet||e.axis.signed!==0||e.direction===-a.sign||
       p.motion==='moving'&&p.delta[0]*a.axis.x+p.delta[1]*a.axis.z<0){
      this.buffer=null
      return r
    }
    if(!e.walking||p.motion!=='stopped'||p.delta.some(v=>v!==0))return r
    // Validate that at least one approach radius of the saved motion
    // remains inside the classifier's receptive window.
    const recent=q.steps.slice(-Math.round((4-e.seconds+q.end)*2))
    const sum=recent.reduce(([x,z],[dx,dz])=>[x+dx,z+dz],[0,0])
    if(Math.hypot(...sum)<1.2)return r
    this.buffer=null
    return this.reset({...a.held,recoveredEnd:true,tail:q.steps,walkConfirmed:true})
  }
}
