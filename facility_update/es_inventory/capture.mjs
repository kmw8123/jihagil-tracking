// A historical-image registration experiment only. No routing or operation flags.
import {distance, advance, vector, norm, dot, turn} from '../surface.mjs'
const fractions=[.2,.4,.6,.8]
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]]
const rotate=([x,y],a,b)=>[x*a-y*b,y*a+x*b]
const sum=v=>v.reduce((s,x)=>s+x,0)

// Use the first observed downward crossing of the stated height; no future frames.
function crossing(points,drop) {
  for(let i=1;i<points.length;i++){
    const l=points[i-1],r=points[i]
    if(l.h<drop&&r.h>=drop){
      const t=(drop-l.h)/(r.h-l.h)
      return l.p.map((x,j)=>x+t*(r.p[j]-x))
    }
  }
  return null
}
function fit(l,rows,origin,prior){
  const height=l.from.point[1]-l.to.point[1]
  const path=l.path.map(q=>({p:vector(origin.point,q),h:l.from.point[1]-q[1]}))
  const u=fractions.map(t=>crossing(rows,t*height)),v=fractions.map(t=>crossing(path,t*height))
  if(u.some(x=>!x)||v.some(x=>!x))return
  const observed=[u[3][0]-u[0][0],u[3][1]-u[0][1]]
  if(norm(observed)<2||dot(observed,l.from.axis)<=0)return
  // 2D similarity about the known starting point. The four fall fractions
  // constrain yaw and distance scale without using the recorded arrival.
  const energy=sum(u.map(x=>dot(x,x)))
  const a=sum(u.map((x,i)=>dot(x,v[i])))/energy
  const b=sum(u.map((x,i)=>turn(x,v[i])))/energy
  if(Math.hypot(Math.atan2(b,a)/prior.angle_rad,Math.log(Math.hypot(a,b))/prior.speed_log)>2.5)return
  if(u.some((x,i)=>norm(add(rotate(x,a,b),v[i].map(t=>-t)))>1.5))return
  return {a,b}
}

function candidate(l,origin,prior,probe,history,all,alignHeight,across){
  if(origin.floor!==l.from.floor||origin.paid!==l.from.paid)return
  const height=l.from.point[1]-l.to.point[1]
  const offset=alignHeight?l.from.point[1]-origin.point[1]:0
  const base=history.at(-1).h+offset
  if(Math.abs(base-height)>.55)return
  const rows=history.map(q=>({h:q.h+offset,p:q.p}))
  const match=fit(l,rows,origin,prior)
  if(!match)return
  const {a,b}=match
  const points=rows.map(r=>advance(origin.point,rotate(r.p,a,b)))
  const nearest=q=>points.reduce((best,p,i)=>distance(p,q)<distance(points[best],q)?i:best,0)
  const start=nearest(l.from.point),end=nearest(l.to.point)
  if(end<=start||distance(points[start],l.from.point)>.85||distance(points[end],l.to.point)>.85)return
  if(across&&!(dot(vector(l.to.point,points.at(-1)),l.to.axis)>0))return
  if(Math.abs(rows[start].h)>.8||Math.abs(rows[end].h-height)>.55)return
  for(let j=start+1;j<end;j++){
    if(dot(vector(points[j-1],points[j]),l.from.axis)<-.25)return
    if(Math.abs(turn(vector(l.from.point,points[j]),l.from.axis))>.85)return
  }
  // Tread evidence never settles a conflict with another plausible facility.
  if(all.some(q=>q.id!==l.id&&q.kind!=='gate'&&q.from.floor===origin.floor&&
    q.from.paid===l.from.paid&&distance(q.from.point,points[start])<2.5&&
    distance(q.to.point,points[end])<2.5))return
  const approach=probe(origin,[...points.slice(1,start),l.from.point])
  if(!approach||approach.crossings||approach.paid!==origin.paid||distance(approach.point,l.from.point)>.05)return
  const landing=probe(l.to,[l.to.point,...points.slice(end+1)])
  if(!landing||landing.crossings||landing.paid!==l.to.paid)return
  return {point:landing.point, floor:l.to.floor, paid:l.to.paid, lane:l, a, b}
}

// Return first proposal. The separate scorer determines whether this is too early.
export function detect(origin,observations,prior,probe,lanes,all,alignHeight=true,across=true){
  let p=[0,0]
  const rows=[]
  for(const q of observations){
    if(!(q.pressure>250&&q.pressure<1150)||q.ms!==rows.length*500)return null
    p=add(p,q.delta)
    const h=8434.5*Math.log(q.pressure/observations[0].pressure)
    rows.push({h,p})
    if(h<1.5||rows.length<10)continue
    const window=rows.slice(-5).map(r=>r.h)
    if(Math.max(...window)-Math.min(...window)>.35)continue
    const hits=lanes.map(l=>candidate(l,origin,prior,probe,rows,all,alignHeight,across)).filter(Boolean)
    if(hits.length===1)return {...hits[0],ms:q.ms}
    if(rows.length>=150)return null
  }
  return null
}

export function corrected(hit,obs,stop,probe){
  if(!hit||hit.ms>stop)return null
  let p=hit.point
  const trail=[p]
  for(const q of obs){
    if(q.ms<=hit.ms||q.ms>stop)continue
    p=advance(p,rotate(q.delta,hit.a,hit.b))
    trail.push(p)
  }
  const r=probe(hit,trail)
  if(!r||r.crossings||r.paid!==hit.paid)return null
  return {point:r.point,floor:hit.floor,paid:hit.paid}
}
