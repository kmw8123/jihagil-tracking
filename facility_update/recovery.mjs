import {Guarded} from './guarded.mjs'
import {advance} from './surface.mjs'
const rotate=([x,z],t,k)=>[k*(x*Math.cos(t)-z*Math.sin(t)),k*(z*Math.cos(t)+x*Math.sin(t))]
export class Recovery extends Guarded {
  constructor(map,origin,prior,probe) {
    // A passed wall test alone does not tell which gate changed the fare state.
    const hit=new WeakMap()
    super(map,origin,prior,(start,path)=>{
      const q=probe(start,path)
      if(q?.crossings===1&&q.hits?.length===1)hit.set(q.point,q.hits[0])
      return q
    })
    this.hit=hit
    this.lastValid=null
    this.gap=0
    this.longGap=false
  }
  gate(){
    if(this.broken&&this.vertical)return null
    const q=super.gate()
    if(!q)return null
    const h=this.hit.get(q.point)
    if(!h?.bankId||h.bankId!==(q.link.bankId??q.link.physicalId))return null
    if(!Number.isInteger(h.index)||h.index<0||h.index>=this.moves.length)return null
    return q
  }
  observeHeight(p){
    const ok=super.observeHeight(p)
    if(!ok){
      this.gap++
      if(this.gap>4)this.longGap=true
      return false
    }
    const h=this.height.at(-1)
    if(this.gap&&this.gap<=4&&!this.longGap&&Number.isFinite(this.lastValid)&&
          this.moves.length>=this.gap&&Math.abs(h-this.lastValid)<=1.25*(this.gap+1)){
      // Interpolate only the interior of the past gap. Do not fill the plateau
      // buffer, create events in the gap, or change any previously emitted fix.
      for(let j=1;j<=this.gap;j++)
        this.moves[this.moves.length-1-this.gap+j].h=this.lastValid+(h-this.lastValid)*j/(this.gap+1)
      this.broken=false
    }
    this.gap=0
    this.lastValid=h
    return true
  }
  landing(){
    if(this.broken||this.height.length<5||this.moves.length<5)return null
    const all=this.moves,original=this.p
    // The final four displacements are evidence of possible walking *beyond*
    // the exit. Do not fit them as part of the slope or cabin.
    const tail=all.slice(-4)
    let q
    try{
      this.moves=all.slice(0,-4)
      this.p=this.moves.at(-1).point
      q=super.landing()
    }finally{
      this.moves=all
      this.p=original
    }
    if(!q||!q.link.eligible)return null
    let b=q.point
    const continuation=tail.map(m=>b=advance(b,rotate(m.v,q.theta,q.factor)))
    const check=this.probe(q.link.to,continuation)
    if(!check||check.crossings!==0||check.paid!==q.link.to.paid)return null
    return {...q,point:check.point}
  }
  step(sample){
    const r=super.step(sample)
    if(!this.broken)this.longGap=false
    if(r.event||r.rejoin){
      this.lastValid=r.event&&r.event.kind!=='gate'?0:this.height.at(-1)??null
      return r
    }
    if(!r.pending||this.broken||this.height.length<5||this.height.some(x=>Math.abs(x)>.12))return r
    const peak=this.moves.reduce((v,m)=>Math.max(v,Math.abs(m.h??0)),0)
    // No choice of another floor on a transient pressure pulse. At low
    // amplitude require a legal walk entirely on the original level.
    if(peak>=1.5||!peak)return r
    const q=this.probe(this.origin,this.moves.map(m=>m.point))
    if(!q||q.crossings||q.paid!==this.paid)return r
    this.origin={floor:this.floor,point:this.p.slice(),paid:this.paid}
    this.moves=[]
    this.vertical=false
    return {...r,pending:false,pulse:true}
  }
}
