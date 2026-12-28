import {terrain} from '../terrain/model.mjs'
import {Direction,Verify} from '../exit_confirm/model.mjs'
import {distance} from '../surface.mjs'

const biases=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]]
const valid=s=>Number.isFinite(s.pressure)&&s.pressure>250&&s.pressure<1150
const fork=t=>Object.assign(Object.create(Object.getPrototypeOf(t)),t,{h:t.h.slice(),beam:t.beam.slice()})
export function adjust(obs,prior,a,b){
  const [x,z]=obs.delta,angle=prior.angle_rad*a
  const m=Math.min(Math.exp(prior.speed_log*b),1.5/Math.max(1e-6,Math.hypot(x,z)))
  const c=m*Math.cos(angle),s=m*Math.sin(angle)
  const delta=[x*c-z*s,x*s+z*c]
  if(Math.hypot(...delta)>1.5)return null
  return {...obs,delta}
}

export class Retrace{
  constructor({map,grid,probe,origin,prior},factory=terrain){
    const T=factory(grid)
    this.t=new T(map,origin,prior,probe)
    this.prior=prior
    this.course=new Direction(prior)
    this.v=new Verify(origin,prior)
    this.history=[]
    this.stats={attempts:0,restarts:0,multi:0,empty:0}
  }
  recover(){
    if(!this.history.some(h=>Math.hypot(...h.s.delta)>0))return
    this.stats.attempts++
    const alternatives=[]
    for(const [a,b] of biases){
      const t=fork(this.history[0].before)
      let r,validPath=true,displacement=0
      for(const [j,{s,raw}] of this.history.entries()){
        const obs=adjust(s,this.prior,a,b)
        if(!obs){validPath=false;break}
        r=t.step(obs)
        // Do not introduce a past event or rewrite an already committed floor or fare.
        if(!t.beam.length){validPath=false;break}
        if(j+1===this.history.length)break
        if(r.event||(!raw.pending&&!r.pending&&(raw.floor!==r.floor||raw.paid!==r.paid))){
          validPath=false;break
        }
        if(!raw.pending){
          const diff=distance(raw.point,t.beam[0].w.point)
          if(diff>2.5){validPath=false;break}
          displacement+=diff*diff
        }
      }
      if(validPath)alternatives.push({t,r,cost:a*a+b*b+displacement/this.history.length})
    }
    if(!alternatives.length)return
    alternatives.sort((a,b)=>a.cost-b.cost)
    const chosen=alternatives[0],q=chosen.t.beam[0]
    // Do not arbitrarily break a tie between different facility histories.
    for(const alt of alternatives.slice(1)){
      const p=alt.t.beam[0]
      if(p.key!==q.key||p.level!==q.level||p.w.paid!==q.w.paid||
        distance(p.w.point,q.w.point)>2.5||alt.r.event?.directionId!==chosen.r.event?.directionId){
        this.stats.multi++
        return
      }
    }
    this.stats.restarts++
    this.t=chosen.t
    return chosen.r
  }
  step({ms,delta,pressure}){
    const s={delta:this.course.update(delta),ms,pressure}
    const live=this.t.beam.length>0
    const before=live?fork(this.t):null
    let raw=this.t.step(s)
    if(live&&valid(s)){
      this.history.push({before,s,raw})
      if(this.history.length>8)this.history.shift()
      if(!this.t.beam.length){
        raw=this.recover()??raw
        this.history=[]
      }
    }
    if(!this.t.beam.length)this.stats.empty=1
    if(raw.event||!this.t.beam.length)this.history=[]
    return this.v.step(raw,s)
  }
}

export function replay(input){
  const t=new Retrace(input)
  const path=input.observations.map(obs=>t.step(obs))
  return {path,stats:t.stats}
}
