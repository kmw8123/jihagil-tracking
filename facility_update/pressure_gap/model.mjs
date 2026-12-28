// Inference only. No access to routes, facility truth, end time or simulator.
import {Filter,choices,lengths,travel} from '../corridor_graph/model.mjs'
import {dot,norm,turn} from '../surface.mjs'

const sq=x=>x*x
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x))
export const horizon=4
const valid=p=>Number.isFinite(p)&&p>=250&&p<=1150

// Retain continuity on already reachable arcs. During the outage do not run
// the pressure likelihood, commit facilities, jump to an entrance or use
// proximity. A lift hypothesis can wait, but cannot depart on missing data.
function coast(state,delta,d){
  const states=new Map()
  const push=q=>{
    const key=[q.arc?.id,q.node?.id,Math.round(q.s/.12),q.floor,+q.paid,q.key,
      q.lift?.e.id,q.cross?.link.directionId,q.arrival?.directionId].join('/')
    if(!states.has(key)||states.get(key).cost>q.cost)states.set(key,q)
  }
  const {speed_log:scale,angle_rad:sd}=state.prior
  for(const p of state.beam){
    if(d<1e-8){push({...p,angle:0});continue}
    if(p.lift)continue
    for(const [e,s] of choices(state.graph,p)){
      if(!e.axis||e.kind==='elevator')continue
      const angle=Math.atan2(turn(e.axis,delta),dot(e.axis,delta))
      if(Math.abs(angle)>1.65)continue
      const residual=wrap(angle-.6*p.angle)
      const angular=.5*sq(residual/sd)+.08*sq(angle/sd)
      for(const step of lengths(d,e.len-s,scale)){
        const q=travel(p,e,s,step)
        if(!q)continue
        q.angle=angle
        q.cost+=angular+.5*sq((step-d)/Math.max(.032,d*scale))
        push(q)
      }
    }
  }
  return [...states.values()].sort((a,b)=>a.cost-b.cost).slice(0,state.size)
}

export class Gap extends Filter{
  constructor(input){
    super(input,40,2)
    this.gap=0
  }
  step({ms,pressure,delta}){
    if(ms!==this.clock+500)throw Error('Nonconsecutive inputs')
    if(valid(pressure)){
      this.gap=0
      return super.step({ms,pressure,delta})
    }
    this.clock=ms
    this.h.length=0
    this.gap++
    const d=delta?.length===2&&delta.every(Number.isFinite)?norm(delta):Infinity
    if(this.gap>horizon || d>1.500001 || (this.ref==null && d>=1e-8)){
      this.beam=[]
    }else{
      if(d>=1e-8)this.moved=true
      this.beam=coast(this,delta,d)
    }
    return {ms,pending:true,event:null}
  }
}
export const make=input=>new Gap(input)
