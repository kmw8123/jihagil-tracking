// A motionless passenger is a separate hypothesis. Never manufacture
// steps for a moving belt. Only accept the first resumed supported walk.
import {advance,distance,dot,norm,turn,vector} from '../surface.mjs'
const rotate=([x,y],a,b)=>[x*a-y*b,y*a+x*b]
const plus=(x,y)=>x.map((v,i)=>v+y[i])

export function estimate(approach,l,origin,prior){
  const u=approach.at(-1).p,v=vector(origin.point,l.from.point)
  if(norm(u)<2||norm(v)<2)return
  const a=dot(u,v)/dot(u,u),b=turn(u,v)/dot(u,u)
  const loss=Math.hypot(Math.log(Math.hypot(a,b))/prior.speed_log,Math.atan2(b,a)/prior.angle_rad)
  if(loss>2.5)return
  const points=approach.map(q=>advance(origin.point,rotate(q.p,a,b)))
  const heading=vector(points.at(-Math.min(4,points.length)),points.at(-1))
  if(norm(heading)<.1||dot(heading,l.from.axis)<.5*norm(heading))return
  return {a,b,points}
}
function match(l,origin,prior,probe,all,before,hold,after,ignoreAlternative){
  if(l.from.floor!==origin.floor||l.from.paid!==origin.paid||l.to.paid!==origin.paid)return
  const fall=origin.point[1]-l.to.point[1]
  if(fall<1.5||Math.abs(before.at(-1).h)>.8)return
  const height=hold.map(q=>q.h)
  if(height.length<4||Math.abs(fall-height.at(-1))>.55||Math.abs(height[0])>.85)return
  const recent=height.slice(-4)
  if(Math.max(...recent)-Math.min(...recent)>.4)return
  let peak=0,confirm=0
  for(const x of height){
    if(x<peak-.48)return
    if(x>peak+.06)confirm++
    peak=Math.max(peak,x)
  }
  if(confirm<3)return
  const fitted=estimate(before,l,origin,prior)
  if(!fitted)return
  const {a,b,points}=fitted
  if(!ignoreAlternative&&all.some(q=>q.id!==l.id&&q.kind!=='gate'&&q.from.floor===origin.floor&&
    q.from.paid===origin.paid&&Math.abs(q.to.point[1]-l.to.point[1])<.8&&
    distance(q.from.point,l.from.point)<2.5))return
  const entry=probe(origin,points.slice(1))
  if(!entry||entry.crossings||entry.paid!==origin.paid||distance(entry.point,l.from.point)>.05)return
  const path=[l.to.point]
  for(const q of after){
    if(Math.abs(q.h-fall)>.55)return
    path.push(advance(path.at(-1),rotate(q.delta,a,b)))
  }
  const d=vector(path[0],path.at(-1))
  if(norm(d)<.8||dot(d,l.to.axis)<.5*norm(d))return
  const end=probe(l.to,path)
  if(!end||end.paid!==l.to.paid||end.crossings)return
  return {point:end.point,floor:l.to.floor,paid:l.to.paid,lane:l,a,b}
}

export function coast(origin,obs,prior,probe,lanes,all,ignoreAlternative=false){
  let p=[0,0],rest=null
  const rows=[]
  for(const {ms,pressure,delta} of obs){
    if(ms!==rows.length*500||!(pressure>250&&pressure<1150)||delta.length!==2||
       !delta.every(Number.isFinite)||norm(delta)>1.500001)return null
    p=plus(p,delta)
    const h=8434.5*Math.log(pressure/obs[0].pressure)
    if(norm(delta)<1e-8&&rows.length&&rest===null)rest={i:rows.length,j:null}
    if(rest&&norm(delta)>=1e-8&&rest.j===null)rest.j=rows.length
    rows.push({p,h,delta})
    if(rest?.j!=null){
      const {i,j}=rest
      if(j-i>=4&&rows.length>j+1){
        const hits=lanes.map(l=>match(l,origin,prior,probe,all,rows.slice(0,i),rows.slice(i,j),
          rows.slice(j),ignoreAlternative)).filter(Boolean)
        if(hits.length===1)return {...hits[0],ms}
      }
      if(j-i<4||rows.length-j>=6)rest=null
    }
    if(rows.length>=150)return null
  }
  return null
}
