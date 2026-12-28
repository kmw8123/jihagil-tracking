import {bank} from '../floor_bank/bank.mjs'

// Keep hypotheses alive for a single uncertain tick. No event can be emitted
// or inferred retroactively. Only ordinary descendants count on the next tick.
export function oneTick(grid,cert,Base=bank(grid,cert)){
  return class Deferred extends Base{
    extend(p,v,h,next){
      const reason=super.extend(p,v,h,next)
      if((reason==='height'||reason==='stationaryHeight')&&!p.ride)
        this.dropped.push({p,v,h})
      return reason
    }
    step(sample){
      this.dropped=[]
      const out=super.step(sample)
      const prohibited=this.grace===true
      this.grace=false
      if(this.legacy||this.beam.length||prohibited||!this.dropped.length)return out
      const options=new Map()
      for(const {p,v,h} of this.dropped){
        for(const offset of [-.15,.15]){
          super.extend(p,v,h+offset,q=>{
            if(q.ride||q.arrival!==p.arrival||q.events.length!==p.events.length||
               q.paid!==p.paid||q.floor!==p.floor||q.w.paid!==p.w.paid||
               q.gate!==p.gate||grid.floor(q.w.i)!==grid.floor(p.w.i))return
            const residual=q.w.point[1]-h
            if(Math.abs(residual)>.45)return
            q.cost+=.5*((residual/.15)**2-((residual-offset)/.15)**2)
            const k=[q.w.i,q.w.paid,q.key,q.gate?.link.directionId,q.landing?.id,q.flight?.sign].join('/')
            if(!options.has(k)||options.get(k).cost>q.cost)options.set(k,q)
          })
        }
      }
      if(!options.size)return out
      this.beam=[...options.values()].sort((a,b)=>a.cost-b.cost).slice(0,40)
      const top=this.beam[0].cost
      for(const q of this.beam)q.cost-=top
      this.grace=true
      return {...out,pending:true,event:null,beam:this.beam.length,grace:true}
    }
  }
}
