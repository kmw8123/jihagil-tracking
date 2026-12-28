// Static experiment fork of the pinned mode 2 online step at 70b1513.
// Same pressure, queue, vertical and display rules.
import {Filter,travel,lengths,choices,approach,proximity,disembark} from '../corridor_graph/model.mjs'
import {norm,dot,turn as signedTurn,vector,distance} from '../surface.mjs'
import {along} from '../path_uncertainty/uncertainty.mjs'
const square=x=>x*x
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x))
const stationary=h=>h.length>=3&&Math.max(...h)-Math.min(...h)<.48&&Math.abs(h.at(-1)-h[0])<.30
function append(q,link){
  q.key+='|'+link.directionId
  q.queue=[...q.queue,link]
  q.since=0
  if(q.uncertainty)q.uncertainty={cross:0,variance:0}
}
function confirm(q,h){
  if(q.cross){
    const {link:l,margin}=q.cross
    if(l.to.paid!==q.paid||l.to.floor!==q.floor)q.cross=null
    else if(dot(vector(l.center,q.point),l.from.axis)>=margin){
      append(q,l)
      q.cross=null
    }
  }
  if(q.arrival&&q.arrival.to.floor===q.floor&&stationary(h)&&
      h.every(y=>Math.abs(y-q.arrival.to.point[1])<.40)){
    append(q,q.arrival)
    q.arrival=null
  }
  return q
}
function vertical(p,e,h,add){
  if(p.cross||p.arrival)return
  const y=h.at(-1)
  const dir=Math.sign(e.b.point[1]-e.a.point[1])
  if(!dir)return
  const height=dir*(y-e.a.point[1])
  if(height<.32||dir*(y-e.b.point[1])>.45||p.lift&&dir*(y-p.lift.h)<-.48)return
  const count=(p.lift?.count??0)+1
  if(count>120)return
  if(count>=4&&Math.abs(y-e.b.point[1])<.35&&stationary(h)){
    const q={...p,node:e.b,point:e.b.point,floor:e.b.floor,lift:null,angle:0}
    append(q,e.link)
    add(q)
  }else add({...p,lift:{e,h:y,count},cost:p.cost+(p.lift?0:1)})
}
function compatible(a,b){
  return a.key===b.key&&a.floor===b.floor&&a.paid===b.paid&&
    a.lift?.e.id===b.lift?.e.id&&a.cross?.link.bankIndex===b.cross?.link.bankIndex&&
    a.arrival?.directionId===b.arrival?.directionId&&distance(a.point,b.point)<=2.5
}
class Experimental extends Filter{
  step({ms,delta,pressure}){
    if(ms!==this.clock+500)throw Error('Nonconsecutive inputs')
    this.clock=ms
    const missing={pending:true,ms,event:null}
    if(!this.beam.length||!Number.isFinite(pressure)||pressure<250||pressure>1150||
        !delta?.every(Number.isFinite)||delta.length!==2||norm(delta)>1.500001){
      this.beam=[]
      return missing
    }
    this.ref??=pressure
    const m=norm(delta)
    if(!this.moved&&m<1e-8&&Math.abs(Math.log(pressure/this.ref))*8434.5<=.30){
      this.n=(this.n??0)+1
      this.ref+=(pressure-this.ref)/this.n
    }else this.moved=true
    const height=this.height-8434.5*Math.log(pressure/this.ref)
    this.h.push(height)
    if(this.h.length>4)this.h.shift()
    const states=new Map()
    const add=q=>{
      if(!q)return
      if(!q.lift){
        const dy=height-q.point[1]
        if(Math.abs(dy)>1.35)return
        q.cost+=.5*square(dy/.25)
        confirm(q,this.h)
      }
      const id=[q.arc?.id,q.node?.id,Math.round(q.s/.12),q.floor,+q.paid,q.key,
        q.lift?.e.id,q.cross?.link.directionId,q.arrival?.directionId].join('/')
      if(!states.has(id)||states.get(id).cost>q.cost)states.set(id,q)
    }
    for(const state of this.beam){
      let p=state
      if(m<1e-8){
        if(p.lift)vertical(p,p.lift.e,this.h,add)
        else{
          add({...p,angle:0})
          if(this.mode&&!p.node)for(const {q,l} of proximity(this.graph,p,this.h))vertical(q,l,this.h,add)
          if(p.node)for(const link of this.graph.next(p.node))
            if(link.kind==='elevator')vertical(p,link,this.h,add)
        }
        continue
      }
      if(p.lift){
        if(!this.mode)continue
        p=disembark(p,this.h)
        if(!p)continue
      }
      const branches=this.mode>=2?[p,...approach(this.graph,p,this.h,delta,this.prior)]:[p]
      if(this.corner)branches.push(...this.corner(this.graph,p,delta,this.prior))
      for(const hypothesis of branches)for(const [e,s] of choices(this.graph,hypothesis)){
        if(hypothesis.only&&hypothesis.only!==e)continue
        if(!e.axis||e.kind==='elevator')continue
        const angle=Math.atan2(signedTurn(e.axis,delta),dot(e.axis,delta))
        const mis=wrap(angle-.6*p.angle)
        if(Math.abs(angle)>1.65)continue
        const angular=.5*square(mis/this.prior.angle_rad)+.08*square(angle/this.prior.angle_rad)
        const extra=this.alternative?.(e,m,angle,this.prior)
        for(const {length:observed,penalty} of extra?[{length:m,penalty:0},extra]:[{length:m,penalty:0}]){
          for(const d of lengths(observed,e.len-s,this.prior.speed_log)){
            if(hypothesis.slack&&d+hypothesis.slack>1.5)continue
            const q=travel(hypothesis,e,s,d)
            if(!q)continue
            q.only=null
            q.slack=0
            q.angle=angle
            q.cost+=angular+penalty+.5*square((d-observed)/Math.max(.032,observed*this.prior.speed_log))
            add(q)
          }
        }
      }
    }
    this.beam=[...states.values()].sort((a,b)=>a.cost-b.cost).slice(0,this.size)
    const top=this.beam[0]
    if(!top)return missing
    let mass=0,same=0
    const best=top.cost
    for(const q of this.beam){
      q.cost-=best
      const w=Math.exp(-q.cost)
      mass+=w
      if(compatible(top,q))same+=w
    }
    if(same<.8*mass||top.lift||top.cross||top.arrival||Math.abs(top.point[1]-height)>.45)return missing
    const event=top.queue[0]??null
    if(event){
      this.beam=this.beam.filter(q=>q.queue[0]?.directionId===event.directionId)
      for(const q of this.beam)q.queue=q.queue.slice(1)
    }
    const flight=top.arc?.kind==='stairs'?{direction:top.arc.link.directionId,progress:top.s/top.arc.len}:null
    return {point:top.point.slice(),floor:top.floor,paid:top.paid,ms,pending:false,event,flight}
  }
}

export function offer(e,m,angle,prior){
  if(e.kind!=='walk'||Math.abs(angle)<=prior.angle_rad)return
  const shorter=along(e,m,angle,prior.angle_rad)
  if(shorter<.05||shorter>=m)return
  // Atypical angle. The ordinary full step stays in the competition.
  return {length:shorter,penalty:Math.log(2)+.5*((m-shorter)/(.5*m))**2}
}

export function corners(graph,p,delta,prior){
  const m=norm(delta)
  if(m<.10||p.cross||p.lift||p.arrival||p.node||p.arc?.kind!=='walk')return []
  const items=[]
  for(const [e,s] of choices(graph,p)){
    const rem=e.len-s
    const sd=Math.max(.12,prior.speed_log*Math.sqrt(2*p.since))
    if(rem<=.01||rem>2.5*sd||rem+m>1.5||!e.axis||
       dot(e.axis,delta)>Math.cos(Math.PI/4)*m||p.paid!==e.b.paid||p.floor!==e.b.floor)continue
    for(const l of graph.next(e.b)){
      if(l.kind!=='walk'||!l.axis||l===e.back||l.b.floor!==p.floor||l.b.paid!==p.paid)continue
      if(dot(e.axis,l.axis)>Math.SQRT1_2||dot(delta,l.axis)<Math.cos(prior.angle_rad)*m)continue
      items.push({...p,node:e.b,point:e.b.point,arc:null,s:0,only:l,slack:rem,
        cost:p.cost+1+.5*(rem/sd)**2})
    }
  }
  return items
}

class Multiple extends Experimental {
  constructor(input,corner){
    super(input,40,2)
    this.alternative=offer
    if(corner)this.corner=corners
  }
}
export const either=input=>new Multiple(input,false)
export const turn=input=>new Multiple(input,true)
