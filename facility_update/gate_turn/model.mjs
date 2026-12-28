import {norm,dot} from '../surface.mjs'
import {choices} from '../corridor_graph/model.mjs'
import {corners} from '../corridor_turn/model.mjs'
import {simultaneous} from '../lift_history/model.mjs'

// Only propose reaching the near side. The existing travel and confirm
// operations must still traverse the crossing and test its far margin.
export function entrance(graph,p,delta,prior){
  const m=norm(delta),out=[]
  if(!Number.isFinite(m)||m<.1||m>=1.5||p.node||p.arc?.kind!=='walk'||p.cross||p.arrival||p.lift)return out
  const sd=Math.max(.12,prior.speed_log*Math.sqrt(2*p.since))
  for(const [e,s] of choices(graph,p)){
    const rem=e.len-s
    if(!e.axis||rem<=.01||rem>2.5*sd||rem+m>1.5||p.paid!==e.b.paid||p.floor!==e.b.floor||
       dot(e.axis,delta)>Math.SQRT1_2*m)continue
    for(const l of graph.next(e.b)){
      if(l.kind!=='gate'||!l.axis||l.a!==e.b||l.b.floor!==p.floor||l.b.paid===p.paid)continue
      const v=l.link
      if(!v?.eligible||!v.directionKnown||v.simulationOnly||v.observationOnly||
         v.from.paid!==p.paid||v.to.paid!==l.b.paid||v.from.floor!==p.floor||v.to.floor!==p.floor)continue
      if(dot(l.axis,e.axis)>Math.SQRT1_2||dot(l.axis,delta)<Math.cos(prior.angle_rad)*m)continue
      out.push({...p,node:e.b,point:e.b.point,arc:null,s:0,only:l,slack:rem,
        cost:p.cost+1+.5*(rem/sd)**2})
    }
  }
  return out
}

export function trial(input){
  const f=simultaneous(input,['extended']),c=f.cases[0]
  let offered=0,first=null
  c.t.corner=(graph,p,d,prior)=>{
    const extra=entrance(graph,p,d,prior)
    if(extra.length){
      offered+=extra.length
      first??=c.t.clock
    }
    return corners(graph,p,d,prior).concat(extra)
  }
  return {step:x=>f.step(x)[0],get beam(){return c.t.beam},attempts:c.attempts,
    get offered(){return offered},get first(){return first}}
}
