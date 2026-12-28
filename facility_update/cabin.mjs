import {History} from './history.mjs'
import {norm,distance} from './surface.mjs'

// Optional second hypothesis, consulted only when the old filter did not
// produce a candidate. Use relative pressure at a walking-to-stop boundary.
export class Cabin extends History{
  landing(){
    const found=super.landing()
    if(found||this.broken||this.height.length<5||this.moves.length<10)return found
    const end=this.moves.length-4
    const before=this.moves.slice(0,end)
    const last=before.findLastIndex(q=>norm(q.v)>.05)
    if(last<0||end-last<5||!Number.isFinite(before[last].h))return null
    const ref=before[last].h
    if(Math.abs(ref)>.7)return null
    const h=this.height.at(-1)
    if(Math.abs(h-ref)<1.5)return null
    const sign=Math.sign(h-ref)
    let peak=ref*sign
    for(const move of before.slice(last+1)){
      if(!Number.isFinite(move.h)||move.h*sign<peak-.35)return null
      peak=Math.max(peak,move.h*sign)
    }
    // A substantial pressure displacement during the approach is not drift.
    if(before.slice(0,last+1).some(q=>!Number.isFinite(q.h)||Math.abs(q.h)>.7))return null
    const all=this.moves,plateau=this.height
    let q
    try{
      this.moves=all.map((m,i)=>({...m,h:i<=last?0:m.h-ref}))
      this.height=plateau.map(v=>v-ref)
      q=super.landing()
    }finally{this.moves=all;this.height=plateau}
    if(!q||q.link.kind!=='elevator'||!q.link.eligible||q.weight<.8)return null
    // Standing on a nearby escalator can yield the same PDR and pressure.
    // Never eliminate that hypothesis just because its horizontal PDR is zero.
    const alternatives=this.pool(false).some(l=>l.kind!=='elevator'&&
      distance(l.from.point,q.link.from.point)<=2.5&&
      Math.sign(l.to.point[1]-l.from.point[1])===sign)
    if(alternatives)return null
    return {...q,dh:h}
  }
}
