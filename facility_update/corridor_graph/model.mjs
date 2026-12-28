// Online filter on all verified open spans. No destination, clock of arrival,
// route order or selected transport mode is visible here.
import {norm,distance,vector,dot,turn} from '../surface.mjs'
import {along,nextVariance,margin} from '../path_uncertainty/uncertainty.mjs'
const square=x=>x*x
const mix=(a,b,t)=>a.map((x,i)=>x+(b[i]-x)*t)
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x))
const point=p=>p.node?.point??mix(p.arc.a.point,p.arc.b.point,p.s/p.arc.len)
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
export function travel(p,e,s,d){
  const t=Math.min(s+d,e.len),end=t>=e.len-1e-7
  const q={...p,arc:end?null:e,node:end?e.b:null,s:end?0:t,since:p.since+d}
  q.point=point(q)
  if(p.uncertainty)q.uncertainty=nextVariance(p.uncertainty,d,p.speedSD)
  if(e.kind==='gate'){
    const after=t>e.len/2+1e-7?e.b.paid:t<e.len/2-1e-7?e.a.paid:p.paid
    if(after!==p.paid){
      if(after!==e.b.paid)return
      if(q.cross){
        if(q.cross.link.bankIndex!==e.link.bankIndex||q.cross.link.from.paid!==after)return
        q.cross=null
      }else q.cross={link:e.link,margin:q.uncertainty?margin(q):Math.max(1.,2.5*p.speedSD*Math.sqrt(2*q.since))}
      q.paid=after
    }
  }
  if(e.kind==='stairs'&&end){
    if(p.floor!==e.b.floor){
      if(q.cross||q.arrival)return
      q.arrival=e.link
      q.floor=e.b.floor
    }
  }
  if(end&&(q.paid!==e.b.paid||q.floor!==e.b.floor))return
  return q
}
export function choices(graph,p){
  if(p.node)return graph.next(p.node).map(e=>[e,0])
  const arcs=[[p.arc,p.s]]
  if(p.arc.back)arcs.push([p.arc.back,p.arc.len-p.s])
  return arcs
}
export function lengths(m,remain,sigma){
  if(!(m>0)||remain<1e-7)return []
  const sd=Math.max(.032,m*sigma)
  const opts=[m,m-sd,m+sd,m-2*sd,m+2*sd]
  if(Math.abs(remain-m)<=3*sd+.04)opts.push(remain)
  return [...new Set(opts)].filter(d=>d>0&&d<=remain+1e-7&&d<=1.500001)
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
export class Filter{
  constructor({graph,origin,prior},beamSize=40,mode=0){
    this.mode=mode
    this.graph=graph
    this.prior=prior
    this.size=beamSize
    this.clock=-500
    this.height=origin.point[1]
    this.h=[]
    this.beam=graph.at(origin).map(node=>({node,s:0,point:node.point,floor:node.floor,paid:node.paid,
      cost:0,queue:[],key:'',angle:0,since:0,speedSD:prior.speed_log,...([3,4].includes(mode)?{uncertainty:{cross:0,variance:0}}:{})}))
  }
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
      for(const hypothesis of branches)for(const [e,s] of choices(this.graph,hypothesis)){
        if(hypothesis.only&&hypothesis.only!==e)continue
        if(!e.axis||e.kind==='elevator')continue
        const angle=Math.atan2(turn(e.axis,delta),dot(e.axis,delta))
        const mis=wrap(angle-.6*p.angle)
        if(Math.abs(angle)>1.65)continue
        const angular=.5*square(mis/this.prior.angle_rad)+.08*square(angle/this.prior.angle_rad)
        const observed=this.mode===6?Math.min(m,along(e,m,angle,this.prior.angle_rad)):
          (this.mode===4||this.mode===5)?along(e,m,angle,this.prior.angle_rad):m
        for(const d of lengths(observed,e.len-s,this.prior.speed_log)){
          const q=travel(hypothesis,e,s,d)
          if(!q)continue
          q.only=null
          q.angle=angle
          q.cost+=angular+.5*square((d-observed)/Math.max(.032,observed*this.prior.speed_log))
          add(q)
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

export function stream(input,observations,create=x=>new Filter(x)){
  const t=create(input)
  let firstLost=-1
  const path=observations.map(({ms,pressure,delta},i)=>{
    const q=t.step({ms,pressure,delta:delta.slice()})
    if(!t.beam.length&&firstLost<0)firstLost=i
    return q
  })
  return {path,firstLost}
}

// This branch enters an elevator only from its registered same-zone approach.
// Never move the candidate across a gate, a different stair or a missing edge.
export function proximity(graph,p,h){
  if(p.cross||p.arrival||p.lift||p.node||p.arc?.kind!=='walk'||h.length<3||
      Math.abs(h.at(-1)-p.point[1])<.32)return []
  const candidates=[]
  for(const [e,s] of choices(graph,p)){
    const r=e.len-s
    if(e.b.floor!==p.floor||e.b.paid!==p.paid||r>1.5)continue
    for(const l of graph.next(e.b)){
      if(l.kind!=='elevator')continue
      const sign=Math.sign(l.b.point[1]-l.a.point[1])
      if((h.at(-1)-p.point[1])*sign<=0)continue
      const q={...p,node:e.b,point:e.b.point,arc:null,s:0,cost:p.cost+1+square(r)}
      candidates.push({q,l})
    }
  }
  return candidates
}

// A real step away from a lift may arrive before the last pressure samples
// settle. It must start close to the supported exit height, and remains
// unannounced until the same original stability check passes.
export function disembark(p,h){
  const v=p.lift
  if(!v||v.count<4)return
  const e=v.e
  const y=e.b.point[1]
  if(Math.abs(y-v.h)>.4||Math.abs(y-h.at(-1))>.4||!e.link?.eligible||
     !e.link.directionKnown||p.paid!==e.b.paid)return
  return {...p,node:e.b,point:e.b.point,floor:e.b.floor,lift:null,angle:0,arrival:e.link}
}
export function approach(graph,p,h,delta,prior){
  if(p.cross||p.arrival||p.node||p.lift||p.arc?.kind!=='walk'||h.length<3||
    Math.abs(h.at(-2)-p.point[1])>.35)return []
  const dy=h.at(-1)-p.point[1]
  if(Math.abs(dy)<.2||norm(delta)<.1)return []
  const candidates=[]
  for(const [e,s] of choices(graph,p)){
    const r=e.len-s
    if(e.b.floor!==p.floor||e.b.paid!==p.paid||r>Math.min(3,Math.max(.35,prior.speed_log*Math.sqrt(2*p.since))))continue
    for(const l of graph.next(e.b)){
      if(l.kind!=='stairs'||!l.axis||!l.link.eligible)continue
      const rise=l.b.point[1]-l.a.point[1]
      const u=dot(l.axis,delta)
      if(u<Math.cos(2*prior.angle_rad)*norm(delta)||rise*dy<=0||Math.abs(dy-rise*u/l.len)>.35)continue
      candidates.push({...p,node:e.b,point:e.b.point,arc:null,s:0,only:l,cost:p.cost+1+square(r)})
    }
  }
  return candidates
}
