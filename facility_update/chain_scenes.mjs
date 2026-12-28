// Synthetic, half-second observations only. This does not authorize a route.
// Only the supplied probe queries app geometry; no planner or destination is read.
import {distance,shift,vector} from './surface.mjs'

const bank=l=>l.bankId??l.physicalId??l.id
const physical=l=>l.physicalId??l.id
const same=(a,b)=>a.floor===b.floor&&a.paid===b.paid
const close=(a,b)=>distance(a,b)<=.03&&Math.abs(a[1]-b[1])<=.30
const xyz=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
const opposite=(a,b)=>a.kind==='gate'&&b.kind==='gate'&&physical(a)===physical(b)
  &&same(a.to,b.from)&&same(b.to,a.from)&&close(a.to.point,b.from.point)&&close(a.from.point,b.to.point)
const key=l=>l.directionId??[l.id,l.direction,l.from.floor,l.to.floor].join('#')
const order=(a,b)=>key(a)<key(b)?-1:key(a)>key(b)?1:0

// Include each corner explicitly; do not cut across an obstacle when sampling.
function path(start,...corners){
  const out=[]
  let p=start
  for(const q of corners){
    const d=distance(p,q),n=d>.0001?Math.ceil(d/.65):0
    for(let j=1;j<=n;j++)out.push(j===n?q.slice():p.map((x,i)=>x+(q[i]-x)*j/n))
    if(n)p=q
  }
  return out
}
function check(probe,start,points,count,paid){
  if(!points.length)return null
  const r=probe(start,points)
  if(!r||r.crossings!==count||r.paid!==paid||!xyz(r.point)||!close(r.point,points.at(-1)))return null
  // The ordinary map probes expose every reached waypoint. A compact probe may
  // omit points when it already rejects off-floor steps and deviations.
  if(r.points&&(r.points.length!==points.length||r.points.some((p,i)=>
    !xyz(p)||!close(p,points[i])||Math.abs(p[1]-start.point[1])>.3)))return null
  return r
}
function gate(link){
  const first=path(link.from.point,link.center),last=path(link.center,link.to.point)
  if(!first.length||!last.length||link.from.floor!==link.to.floor||link.from.paid===link.to.paid)return null
  return {points:first.concat(last),afterCenter:first.length,bankId:bank(link)}
}
// Probe path[0] is the first newly reached point, i.e. truth[startIndex+1].
// Without instrumented hits, follow scenes.mjs (the frame after the centre).
function crossing(r,ordinal,offset,g){
  const hit=r.hits?.[ordinal]
  if(hit&&Object.hasOwn(hit,'bankId')&&hit.bankId!==g.bankId)return null
  const i=hit?.index
  if(i==null)return offset+g.afterCenter
  return Number.isInteger(i)&&i>=offset&&i<offset+g.points.length?i:null
}
function firstPass(link,probe){
  const a=link.from,g=gate(link)
  if(!g)return null
  for(const length of a.axis?[12,8,5,3,1.5,0]:[0]){
    const origin={floor:a.floor,paid:a.paid,point:length?shift(a.point,a.axis,-length):a.point.slice()}
    const approach=path(origin.point,a.point)
    if(length&&!check(probe,origin,approach,0,a.paid))continue
    const points=approach.concat(g.points)
    const test=check(probe,origin,points,1,link.to.paid)
    if(test&&crossing(test,0,approach.length,g)!=null)
      return {link,origin,points,g,offset:approach.length}
  }
  return null
}
function* between(first,second,back){
  const a=first.to,b=second.from
  if(back){
    if(!a.axis)return
    // A real departure and return on the paid side; no instant reversal.
    for(const d of [8,5,3,1.5])yield path(a.point,shift(a.point,a.axis,d),b.point)
    return
  }
  yield path(a.point,b.point)
  if(a.axis&&b.axis)yield path(a.point,shift(a.point,a.axis,1.5),shift(b.point,b.axis,-1.5),b.point)
  const [x,y,z]=a.point,[u,,v]=b.point
  if(Math.abs(x-u)>.5&&Math.abs(z-v)>.5){
    yield path(a.point,[x,y,v],b.point)
    yield path(a.point,[u,y,z],b.point)
  }
}
function build(first,second,probe,back){
  const a=first.link.to,b=second.from
  const g=second.kind==='gate'?gate(second):null
  if(second.kind==='gate'&&!g)return null
  for(const middle of between(first.link,second,back)){
    if(middle.length<3||middle.length>100||!check(probe,a,middle,0,b.paid))continue
    const prefix=first.points.length+middle.length
    const points=first.points.concat(middle,g?g.points:[])
    // Prove continuous reachability again from the original approach. A reset at
    // the previous gate could silently snap to the opposite face of a wall.
    const test=check(probe,first.origin,points,g?2:1,g?second.to.paid:b.paid)
    if(!test)continue
    const fi=crossing(test,0,first.offset,first.g)
    const si=g?crossing(test,1,prefix,g):null
    if(fi==null||(g&&si==null))continue
    if(g&&!check(probe,b,g.points,1,second.to.paid))continue
    return make(first,second,test.points??points,fi,si,probe)
  }
  return null
}
function make(first,second,flat,fi,si,probe){
  const origin=first.origin
  const truth=[{...origin,point:origin.point.slice(),h:0,step:[0,0]}]
  const push=(point,h,floor,category)=>truth.push({point:point.slice(),step:vector(truth.at(-1).point,point),h,floor,category})
  const rest=n=>{
    const {point,h,floor}=truth.at(-1)
    for(let i=0;i<n;i++)push(point,h,floor,'stop')
  }
  rest(6)
  const base=truth.length
  for(const p of flat)push(p,0,origin.floor,'flat')
  const crossed=[base+fi]
  const end=second.to
  if(si!=null)crossed.push(base+si)
  else{
    // Same synthetic vertical leg as scenes.mjs. The map describes its two
    // landings, not an independently measured path between them.
    const p=truth.at(-1).point,q=end.point,h=q[1]-p[1]
    const n=Math.max(6,Math.ceil(Math.max(Math.abs(h)/(second.kind==='elevator'?.55:.22),distance(p,q)/.55)))
    for(let j=1;j<=n;j++)push(q.map((x,k)=>p[k]+(x-p[k])*j/n),h*j/n,end.floor,second.kind)
    crossed.push(truth.length-1)
    rest(5)
  }
  // Keep the same final hold as single-facility examples. Optional walk-out is
  // used only if the entire flat continuation preserves the fare state.
  for(const d of [5,3,1.5]){
    const last=truth.at(-1)
    const start={point:last.point,floor:end.floor,paid:end.paid}
    const tail=path(last.point,shift(last.point,end.axis??[1,0],d))
    const test=check(probe,start,tail,0,end.paid)
    if(!test)continue
    for(const p of test.points??tail)push(p,last.h,end.floor,'flat')
    break
  }
  rest(8)
  return {origin,truth,links:[first.link,second],crossed,settled:crossed.slice()}
}
function onward(first,links,probe){
  const at=first.link.to,d=l=>distance(at.point,l.from.point)
  const c=links.filter(l=>same(at,l.from)&&Math.abs(at.point[1]-l.from.point[1])<=.3&&
    bank(l)!==bank(first.link)&&d(l)>=1.5&&d(l)<=42)
  c.sort((a,b)=>d(a)-d(b)||order(a,b))
  // Bound the number of tested rays even at large stations.
  for(const second of [...c.filter(l=>l.kind!=='gate').slice(0,6),...c.filter(l=>l.kind==='gate').slice(0,3)]){
    const result=build(first,second,probe,false)
    if(result)return result
  }
  return null
}
export function chains(map,probe){
  const links=map.links.filter(l=>l.eligible)
  const gates=links.filter(l=>l.kind==='gate').sort(order)
  const groups=new Map()
  for(const l of gates){
    const k=physical(l)
    if(!groups.has(k))groups.set(k,[])
    groups.get(k).push(l)
  }
  const data=[]
  for(const group of groups.values()){
    const entering=l=>l.from.paid===false||l.from.paid==='outside'
    group.sort((a,b)=>Number(entering(b))-Number(entering(a))||order(a,b))
    let next=null,back=null
    for(const l of group){
      const first=firstPass(l,probe)
      if(!first)continue
      next??=onward(first,links,probe)
      const reverse=group.find(r=>opposite(l,r))
      if(reverse&&!back)back=build(first,reverse,probe,true)
      if(next&&back)break
    }
    if(next)data.push(next)
    if(back)data.push(back)
  }
  return data
}
