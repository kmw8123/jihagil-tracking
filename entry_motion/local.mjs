import {EntryWalk} from './entry.mjs'
import {HeadingWalk} from '../deck_tracking/live.mjs'
// A user's current velocity cannot serve as a heading on the earlier
// segment being reconstructed during catch-up. Only test entry locally.
export class LocalEntry extends EntryWalk{
 plan(f,budget){
   const p=this.surface.point
   const drift=Math.hypot(p[0]-this.xy[0],p[2]-this.xy[1])
   if(this.trail.length||drift>1.65||this.conflict>0&&!this.surface.accepts(f))
     return HeadingWalk.prototype.plan.call(this,f,budget)
   return super.plan(f,budget)
 }
}
