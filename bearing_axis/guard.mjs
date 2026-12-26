// Three independent cursors; only the visible one is allowed to publish events.
import {HeadingBias} from './bias.mjs'
function shadow(trial,ms,dx,dz){
 const before=trial.w.point.slice()
 trial.push(ms,dx,dz)
 if(!trial.located)return 0
 const [x,,z]=trial.w.point
 return Math.hypot(x-before[0]-dx,z-before[2]-dz)
}
export class MotionGuard {
 constructor(factory,axis){
    this.bias=new HeadingBias(axis)
    this.bare=factory()
    this.rotated=factory()
    this.current=factory()
    this.rawLoss=0;this.newLoss=0
    this.trust=false;this.last=0
 }
 get w(){return this.current.w}
 get located(){return this.current.located}
 push(ms,dx,dz){
    const dt=ms-this.last
    if(!(dt>0))throw RangeError('Clock')
    this.last=ms
    const d=Math.hypot(dx,dz)
    const proposal=this.bias.push(ms,dx,dz)
    if(!proposal||dt>750||d>dt*.0035+.016||!this.located){
       this.trust=false
       return this.current.push(ms,null,null)
    }
    const [u,v]=proposal
    const decay=Math.exp(-d/15)
    this.rawLoss=decay*this.rawLoss+shadow(this.bare,ms,dx,dz)
    this.newLoss=decay*this.newLoss+shadow(this.rotated,ms,u,v)
    const advantage=this.rawLoss-this.newLoss
    if(advantage>.15&&this.bias.reliable)this.trust=true
    if(advantage<=0||!this.bias.reliable)this.trust=false
    if(!this.trust||d<.03)return this.current.push(ms,dx,dz)
    let a=u,b=v
    const now=this.current.w,goal=this.rotated.w
    // Catch up only on the same physical side and deck, always through map.walk.
    if(now.paid===goal.paid&&!!now.transferred===!!goal.transferred&&
      Math.abs(now.point[1]-goal.point[1])<.10){
       const x=goal.point[0]-now.point[0]-u,z=goal.point[2]-now.point[2]-v
       const gap=Math.hypot(x,z)
       if(gap>0&&gap<=.90){
         const rate=Math.min(1,.15/gap,d*.35/gap)
         const targetX=a+x*rate,targetZ=b+z*rate
         const trial=this.current.map.walk(now,targetX,targetZ,Math.hypot(targetX,targetZ))
         if(trial.paid===now.paid&&!!trial.transferred===!!now.transferred&&
            Math.abs(trial.point[1]-now.point[1])<.10){a=targetX;b=targetZ}
       }
    }
    const scale=Math.min(1,dt*.0035/Math.max(1e-8,Math.hypot(a,b)))
    return this.current.push(ms,a*scale,b*scale)
 }
}
