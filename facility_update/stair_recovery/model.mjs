import {projected} from '../stair_pair/model.mjs'
import {dot,norm,vector,distance} from '../surface.mjs'

export function consistent(l,obs,prior,heights){
  const axis=vector(l.from.point,l.to.point),len=norm(axis)
  const rise=l.to.point[1]-l.from.point[1],dir=Math.sign(rise)
  if(len<.15||Math.abs(rise)<1.5||heights.length<3||
    heights.length!==obs.length||!heights.every(Number.isFinite))return false
  const travel=[0,0]
  let hi=0
  for(let j=0;j<obs.length;j++){
    const [x,z]=obs[j].delta
    const climb=dir*(heights[j]-l.from.point[1])
    if(!(norm([x,z])>.05)||dot([x,z],axis)<=0||climb<hi-.25||climb>=Math.abs(rise))return false
    hi=Math.max(hi,climb)
    travel[0]+=x;travel[1]+=z
  }
  const projected=dot(travel,axis)/len
  const diff=Math.abs(heights.at(-1)-l.from.point[1]-projected*rise/len)
  return dir*(heights.at(-1)-l.from.point[1])>=.55&&projected>=1&&projected<len&&
    projected>=norm(travel)*Math.cos(2*prior.angle_rad)&&diff<=.45
}

export function entrance(g,probe,p,l,prior){
  if(p.level!==l.from.floor||p.level===l.to.floor||p.gate||p.transit||p.ride||p.hold||
    p.openFlight||p.arrivalMark||g.progress(p.w.i)!=null||g.level(p.w.i)!==p.level||
    l.from.paid!==(p.w.paid>=0)||l.to.paid!==l.from.paid)return
  const b=l.from.point,d=distance(p.w.point,b)
  if(d>Math.min(5,Math.max(.3,2*prior.speed_log*Math.sqrt(2*p.length)))||
    Math.abs(p.w.point[1]-b[1])>.30)return
  const hit=probe({point:p.w.point,floor:p.level,paid:l.from.paid},[b])
  if(!hit||hit.crossings||hit.paid!==l.from.paid||distance(hit.point,b)>.03)return
  let w=p.w
  for(let i=Math.ceil(d/g.pitch);i>0;i--){
    const [x,z]=vector(w.point,b).map(v=>v/i)
    const q=g.walk(w,x,z,Math.hypot(x,z),true)
    if(q.paid!==p.w.paid||g.level(q.i)!==p.level||g.progress(q.i)!=null||
      Math.abs(q.point[1]-b[1])>.30||
      Math.hypot(q.point[0]-w.point[0]-x,q.point[2]-w.point[2]-z)>.001)return
    w=q
  }
  if(distance(w.point,b)<.03)return {w,d}
}

const fork=t=>Object.assign(Object.create(Object.getPrototypeOf(t)),t,{h:t.h.slice(),beam:t.beam.slice()})
export function source(history,env){
  const {grid,probe,map,prior}=env
  const base=history[0].before
  if(!base.beam.length||!base.ref||!base.h.length)return
  const obs=history.map(o=>o.s)
  const h=obs.map(s=>base.origin-8434.5*Math.log(s.pressure/base.ref))
  const sum=base.beam.reduce((n,p)=>n+Math.exp(-p.cost),0)
  const candidates=[]
  for(const l of map.links){
    if(!['stairs','escalator'].includes(l.kind)||Math.abs(l.from.point[1]-base.h.at(-1))>.30||
      !consistent(l,obs,prior,h))continue
    const rows=[]
    for(const p of base.beam){
      if(p.events.length!==base.events)continue
      const fit=entrance(grid,probe,p,l,prior)
      if(fit)rows.push({p,...fit})
    }
    if(!rows.length)continue
    if(l.kind!=='stairs'||!l.directionId||!l.directionKnown||!l.eligible)return
    candidates.push({l,rows})
  }
  if(candidates.length!==1)return
  const {l,rows}=candidates[0]
  const first=rows[0].p
  const agreeing=rows.filter(q=>q.p.w.paid===first.w.paid&&q.p.key===first.key)
  if(agreeing.reduce((n,r)=>n+Math.exp(-r.p.cost),0)<.8*sum)return
  const {p,w,d}=agreeing.sort((a,b)=>a.p.cost+a.d*a.d/4-b.p.cost-b.d*b.d/4)[0]
  const t=fork(base)
  t.beam=[{...p,w,rx:0,rz:0,drag:0,cost:0}]
  let r
  for(const {s,raw} of history){
    r=t.step(s)
    const best=t.beam[0],flight=best&&grid.flight(best.w.i)
    if(!flight||flight.id!==l.id||r.event||best.events.length!==base.events||
       best.level!==p.level||best.w.paid!==p.w.paid||best.gate||best.ride||
       raw.event||(!raw.pending&&(raw.floor!==p.level||raw.paid!==l.from.paid)))return
  }
  if(!t.beam[0].openFlight||t.beam[0].hold)return
  return {t,r,l,d}
}

export function recovered(input){
  const f=projected(input),recover=f.recover
  f.interventions=[]
  f.recover=function(){
    const count=this.stats.multi
    const result=recover.call(this)
    if(result||this.stats.multi!==count||this.t.beam.length||this.v.wait.length)return result
    const tries=[]
    for(let n=3;n<=6&&n<=this.history.length;n++){
      const h=this.history.slice(-n)
      if(h[0].before.events!==this.t.events)continue
      const alt=source(h,input)
      if(alt)tries.push(alt)
    }
    if(!tries.length||tries.some(x=>x.l.directionId!==tries[0].l.directionId))return
    const {t,r,d}=tries[0]
    this.t=t
    this.interventions.push(d)
    return r
  }
  return f
}
