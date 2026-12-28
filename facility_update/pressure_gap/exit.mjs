// Follow-up diagnostic, not a replacement for the preregistered Gap replay.
import {Gap,horizon} from './model.mjs'

export class Exit extends Gap{
  step(tick){
    // At most a tentative endpoint on the SAME already activated lift.
    // No pressure-band decision or event emission is allowed in this branch.
    if(tick.pressure===null&&this.gap<horizon&&tick.delta?.length===2&&
        Math.hypot(...tick.delta)>=1e-8){
      this.beam=this.beam.map(p=>{
        const v=p.lift
        if(!v||v.count<4||p.cross||p.arrival)return p
        const e=v.e
        if(e.kind!=='elevator'||!e.link?.eligible||!e.link.directionKnown||
           p.paid!==e.b.paid||Math.abs(v.h-e.b.point[1])>1.35)return p
        return {...p,node:e.b,point:e.b.point,floor:e.b.floor,lift:null,angle:0,arrival:e.link}
      })
    }
    return super.step(tick)
  }
}
export const leave=x=>new Exit(x)
