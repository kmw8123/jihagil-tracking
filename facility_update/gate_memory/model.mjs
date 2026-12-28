import {norm,dot} from '../surface.mjs'
import {choices} from '../corridor_graph/model.mjs'
import {corners} from '../corridor_turn/model.mjs'
import {entrance} from '../gate_turn/model.mjs'
import {simultaneous} from '../lift_history/model.mjs'

const clear=p=>p&&!p.lift&&!p.cross&&!p.arrival&&!p.queue.length
const same=(p,q)=>p.key===q.key&&p.paid===q.paid&&p.floor===q.floor
const valid=l=>l.kind==='gate'&&l.axis&&l.a.paid!==l.b.paid&&l.a.floor===l.b.floor&&
  l.link?.eligible&&l.link.directionKnown&&!l.link.simulationOnly&&!l.link.observationOnly&&
  l.link.from.floor===l.a.floor&&l.link.from.paid===l.a.paid&&l.link.to.floor===l.b.floor&&l.link.to.paid===l.b.paid
// Store only hypotheses actually on a registered walk into a gate.
export function nearby(graph,beam){
  const entries=new Map()
  if(!clear(beam[0]))return []
  for(const p of beam){
    if(!clear(p)||!same(p,beam[0])||p.arc?.kind!=='walk'||p.cost>6)continue
    for(const [e,s] of choices(graph,p)){
      if(!e.axis||e.len-s>1.5||e.b.floor!==p.floor||e.b.paid!==p.paid)continue
      for(const l of graph.next(e.b)){
        if(!valid(l)||l.a!==e.b||dot(l.axis,e.axis)>Math.SQRT1_2)continue
        const k=e.id+'/'+l.id
        if(!entries.has(k))entries.set(k,{p,e,l,rem:e.len-s})
      }
    }
  }
  return [...entries.values()]
}
export function reconsider(p,delta,prior,history){
  if(!clear(p)||history.length<3||p.node||p.arc?.kind!=='walk')return []
  const m=norm(delta)
  if(m<.1||m>1.5)return []
  const options=new Map()
  let d=0,x=0,y=0
  for(let j=history.length-1;j>=0;j--){
    const tick=history[j]
    x+=tick.delta[0];y+=tick.delta[1];d+=norm(tick.delta)
    if(history.length-j<3||Math.hypot(x,y)<.9*d)continue
    for(const {p:q,e,l,rem} of tick.entries){
      if(!same(q,p)||dot(e.axis,[x,y])<d*Math.cos(2*prior.angle_rad)||
         dot(l.axis,delta)<m*Math.cos(prior.angle_rad)||dot([x,y],delta)>m*Math.hypot(x,y)*Math.SQRT1_2)continue
      const residual=d-rem,sd=prior.speed_log*Math.sqrt(4.5*(q.since+rem))
      if(residual<0||sd<.1||residual>Math.min(3*sd,6))continue
      const cost=q.cost+2+.5*(residual/sd)**2
      if(options.has(l.id)&&options.get(l.id).cost<=cost)continue
      options.set(l.id,{...q,point:l.a.point,node:l.a,arc:null,s:0,since:q.since+rem,slack:0,only:l,cost})
    }
  }
  return options.size===1?[...options.values()]:[]
}
export function trial(input){
  const f=simultaneous(input,['extended']),c=f.cases[0]
  let offered=0,remembered=0,first=null
  const history=[]
  c.t.corner=(graph,p,d,prior)=>{
    const extra=entrance(graph,p,d,prior)
    if(p===c.t.beam[0]){
      const late=reconsider(p,d,prior,history)
      remembered+=late.length
      extra.push(...late)
    }
    if(extra.length){
      offered+=extra.length
      first??=c.t.clock
    }
    return corners(graph,p,d,prior).concat(extra)
  }
  return {
    step(x){
      const delta=x.delta
      const keep=delta?.length===2&&delta.every(Number.isFinite)&&norm(delta)>.05&&norm(delta)<=1.5&&
         Number.isFinite(x.pressure)&&x.pressure>=250&&x.pressure<=1150&&clear(c.t.beam[0])
      const entries=keep?nearby(input.graph,c.t.beam):[]
      const out=f.step(x)[0]
      if(!keep||!c.t.beam.length||out.event||c.t.beam[0].lift)history.length=0
      else{
        history.push({entries,delta:delta.slice()})
        if(history.length>16)history.shift()
      }
      return out
    },
    get beam(){return c.t.beam},attempts:c.attempts,get offered(){return offered},
    get remembered(){return remembered},get first(){return first}
  }
}
