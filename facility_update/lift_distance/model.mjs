import {norm,dot} from '../surface.mjs'
import {choices} from '../corridor_graph/model.mjs'
import {choose} from '../lift_reserve/model.mjs'
import {simultaneous,restore} from '../lift_history/model.mjs'

const live=p=>!p.cross&&!p.lift&&!p.arrival&&!p.queue.length&&(!!p.node||p.arc?.kind==='walk')
const level=(p,n)=>p.floor===n.floor&&p.paid===n.paid&&Math.abs(p.point[1]-n.point[1])<=.35
const walk=(p,e)=>e.kind==='walk'&&e.len>0&&e.axis&&level(p,e.a)&&level(p,e.b)
const allowed=(p,e)=>e.kind==='elevator'&&e.link?.eligible&&e.link.directionKnown&&
  !e.link.simulationOnly&&!e.link.observationOnly&&e.link.directionId!=null&&
  e.a.paid===p.paid&&e.b.paid===p.paid&&e.b.floor!==p.floor&&Math.abs(e.b.point[1]-e.a.point[1])>=1.5

// Only connected, same-fare walking arcs. Never use a route computed for a destination.
export function paths(graph,p,limit){
  const best=new Map(),open=new Set(),items=[]
  function visit(n,d,tail){
    if(d>limit||!level(p,n)||best.has(n)&&best.get(n).d<=d)return
    best.set(n,{d,tail})
    open.add(n)
  }
  if(!live(p))return items
  if(p.node)visit(p.node,0,[])
  else for(const [e,s] of choices(graph,p)){
    if(walk(p,e))visit(e.b,e.len-s,[{axis:e.axis,len:e.len-s}])
  }
  while(open.size){
    let n
    for(const b of open)if(!n||best.get(b).d<best.get(n).d)n=b
    open.delete(n)
    const {d,tail}=best.get(n)
    for(const e of graph.next(n)){
      if(allowed(p,e))items.push({e,d,tail})
      if(walk(p,e))visit(e.b,d+e.len,[...tail,{axis:e.axis,len:e.len}])
    }
  }
  return items
}

// Exact variance of a sum of distances with AR(1) relative speed errors,
// using the linearized speed scale and the simulator's fixed coefficient.
export function profile(deltas,prior){
  let length=0,v=0,r=0
  const steps=[]
  for(const delta of deltas){
    const m=norm(delta)
    if(!(m>0&&m<=1.500001))return
    length+=m
    r*=.8
    v+=m*(m+2*r)
    r+=m
    steps.push({axis:delta.map(x=>x/m),len:m})
  }
  return {length,sd:prior.speed_log*Math.sqrt(v),steps}
}
export function consistent({length,sd,steps},route,prior){
  const {d,tail}=route
  if(!(sd>0)||d<2||length<2||Math.abs(length-d)>3*sd)return false
  // Put the two sequences on the same arc-length clock. Compare headings
  // over every overlap, with a separate check on the last 1.5m.
  let i=0,j=0,x=0,y=0,s=0,agreement=0
  const a=[0,0],b=[0,0]
  while(i<steps.length&&j<tail.length){
    const u=steps[i],w=tail[j]
    const z=Math.min(u.len*d/length-x,w.len-y)
    if(z<0)return false
    agreement+=dot(u.axis,w.axis)*z
    const end=Math.max(0,s+z-Math.max(s,d-1.5))
    for(let k=0;k<2;k++){a[k]+=end*u.axis[k];b[k]+=end*w.axis[k]}
    s+=z;x+=z;y+=z
    if(x>=u.len*d/length-1e-8){i++;x=0}
    if(y>=w.len-1e-8){j++;y=0}
  }
  return Math.abs(s-d)<1e-5&&agreement>=d*Math.cos(2.5*prior.angle_rad)&&
    norm(a)>.5&&norm(b)>.5&&dot(a,b)>=Math.SQRT1_2*norm(a)*norm(b)
}

export function consistentBeam(beam,key){
  let total=0,agree=0
  for(const p of beam){
    const w=Math.exp(-p.cost)
    total+=w
    if(live(p)&&p.key===key.key&&level(p,key))agree+=w
  }
  return total>0&&agree>=.8*total
}
export function candidate(graph,prior,anchor,deltas,stop,delta){
  const obs=profile(deltas,prior)
  if(!obs||!anchor?.length||!stop||obs.length<2)return
  const list=[]
  let total=0
  for(const p of anchor){
    const w=Math.exp(-p.cost)
    total+=w
    if(!live(p)||p.key!==anchor[0].key||!level(p,anchor[0])||w<1e-6)continue
    const seen=new Map()
    for(const route of paths(graph,p,obs.length+3*obs.sd)){
      if(!consistent(obs,route,prior))continue
      const key=route.e.link.directionId
      const d=Math.abs(route.d-obs.length)
      if(!seen.has(key)||seen.get(key).d>d)
        seen.set(key,{e:route.e,d,sign:1,p,sd:obs.sd})
    }
    list.push(...seen.values())
  }
  const proposal={list,total,heights:stop.heights,old:[]}
  const best=choose(proposal,stop.heights,delta,graph)
  if(!best)return
  for(const old of [stop,...stop.old])for(const a of old.list){
    if(Math.abs(a.e.b.point[1]-stop.heights.at(-1))>.4)continue
    if(a.e.link.directionId!==best.e.link.directionId||a.p.key!==best.p.key)return
  }
  return proposal
}
const valid=x=>x.delta?.length===2&&x.delta.every(Number.isFinite)&&norm(x.delta)<=1.500001&&
  Number.isFinite(x.pressure)&&x.pressure>=250&&x.pressure<=1150

// Joint execution shares the pinned filter until two approaches diverge.
// Each model still receives just one sample, in order, at the same time.
export function pair(input){
  const f=simultaneous(input,['extended','extended'])
  const c=f.cases[1],extra=[]
  let anchor=c.t.beam,last=anchor,steps=[],ready=false,drop=0,wasStill=true
  function clear(){anchor=null;steps=[];ready=false;drop=0}
  return {cases:f.cases,extra,get context(){return {anchor,steps,ready,stop:c.stop}},step({ms,pressure,delta}){
    const x={ms,pressure,delta}
    if(!valid(x)){clear();return f.step(x)}
    const still=norm(delta)<1e-8
    if(still&&!wasStill){
      ready=!!anchor&&drop<=4&&Math.abs(c.t.h.at(-1)-anchor[0].point[1])<=.35&&consistentBeam(c.t.beam.length?c.t.beam:last,anchor[0])
    }
    if(!still&&wasStill&&steps.length){
      if(ready&&!c.t.beam.length&&c.stop&&!restore(c.stop,delta,input.graph)){
        const q=candidate(input.graph,input.prior,anchor,steps,c.stop,delta)
        if(q){
          c.stop=q
          extra.push(ms)
        }
      }
      clear()
    }
    if(!still&&anchor){
      if(steps.length>=1200)clear()
      else steps.push(delta.slice())
    }
    const out=f.step(x)
    if(out[1].event)clear()
    if(!c.t.beam.length)drop++
    else{
      last=c.t.beam
      drop=0
      if(!anchor&&!out[1].pending&&live(last[0])&&consistentBeam(last,last[0]))anchor=last
    }
    wasStill=still
    return out
  }}
}
