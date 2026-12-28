// Optional short-lived observer. The caller supplies a tracker proposal,
// never the exit selected by a route or a known event time.
import {norm,dot,distance,shift} from '../surface.mjs'

const outgoing=(graph,n)=>graph.next(n).filter(e=>e.kind==='walk'&&e.axis&&e.len>0&&
  e.a.floor===e.b.floor&&e.a.paid===e.b.paid&&Math.abs(e.a.point[1]-e.b.point[1])<.35)
const limit=(x,a,b)=>Math.max(a,Math.min(x,b))

// A local hypothesis covers the first corridor, including a legal reverse
// back to the same door. A turn onto another passage is deliberately held.
export function advanceAlong(e,steps,prior){
  if(!steps.length)return
  let progress=0,out=0,back=0,alignment=0,length=0,v=0,r=0,backCount=0
  const repair=steps.length>1&&dot(steps[0].axis,steps[1].axis)<-Math.SQRT1_2
  for(const [j,s] of steps.entries()){
    const axis=repair&&!j?steps[1].axis:s.axis
    const c=dot(axis,e.axis)
    if(c<0){
      if(!e.back||out<1.25)return
      back+=s.len
      backCount++
    }else{
      if(back>0)return
      out+=s.len
    }
    alignment+=Math.abs(c)*s.len
    length+=s.len
    v+=s.len*(s.len+1.6*r);r=s.len+.8*r
    progress=out-back
    const allowance=Math.max(.3,2.5*prior.speed_log*Math.sqrt(v))
    if(progress < -allowance||progress>e.len+allowance)return
  }
  if(alignment/length<(steps.length===1?Math.SQRT1_2:Math.cos(2.5*prior.angle_rad)))return
  const returned=backCount>=2&&Math.abs(progress)<=.65
  return {e,progress,point:shift(e.a.point,e.axis,limit(progress,0,e.len)),
    returned,repair,furthest:Math.min(out,e.len),agreement:alignment/length}
}

// A missing edge is insufficient to rule out a person on the original
// floor. Check the same physical heading and several ranges on the 3D
// collision surface. No actual post-exit trajectory is passed in.
export function supports(probe,n,axis,s){
  if(!probe)return true
  const p=shift(n.point,axis,s)
  const q=probe(n,[p])
  return !!q&&!q.crossings&&q.paid===n.paid&&distance(q.point,p)<.001
}
export function watchExit({graph,prior,probe},link){
  if(!link?.eligible||link.kind!=='elevator'||!link.directionKnown||link.simulationOnly||link.observationOnly)return
  const lifts=graph.at(link.from).flatMap(n=>graph.next(n)).filter(e=>e.kind==='elevator'&&
    e.link.directionId===link.directionId&&e.b.floor===link.to.floor&&e.a.paid===e.b.paid)
  if(lifts.length!==1)return
  const {a,b}=lifts[0],entry=outgoing(graph,a),landing=outgoing(graph,b)
  const steps=[]
  let closed=false,ref=null
  return ({delta,pressure})=>{
    if(closed)return
    if(!Number.isFinite(pressure)||pressure<250||pressure>1150||delta?.length!==2||
       !delta.every(Number.isFinite)||norm(delta)>1.500001) {closed=true;return}
    ref??=pressure
    if(Math.abs(Math.log(pressure/ref)*8434.5)>1){closed=true;return}
    const len=norm(delta)
    if(len>.001)steps.push({len,axis:delta.map(x=>x/len)})
    if(!steps.length||steps.length>10)return
    const matches=arcs=>arcs.map(e=>advanceAlong(e,steps,prior)).filter(Boolean)
    const targets=matches(landing),origins=matches(entry)
    const best=targets.length===1?targets[0]:null
    const distinct=!!best&&!origins.length
    const sourceLegal=distinct&&[1,.8].some(k=>supports(probe,a,best.e.axis,k*best.furthest))
    return {n:steps.length,landings:targets.length,sources:origins.length,best,distinct,
      sourceLegal,decisive:distinct&&!sourceLegal&&steps.length>=3}
  }
}
