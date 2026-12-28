// Independent clock generator for stress cases. Never used by the filter.
// Re-sample straight pieces at constant speed. Keep each corner and re-test
// the full path in the actual collision engine, including exact charge events.
import {distance,norm,vector,dot,turn} from '../surface.mjs'
const bank=l=>l.bankId??l.physicalId
function flat(corners,speed){
  const path=[]
  let i=0
  while(i<corners.length-1){
    if(distance(corners[i],corners[i+1])<.0001){i++;continue}
    const a=corners[i],v=vector(a,corners[i+1])
    let j=i+1
    while(j+1<corners.length){
      const w=vector(corners[j],corners[j+1])
      if(norm(w)<.0001||dot(v,w)<=0||Math.abs(turn(v,w))>.0001*norm(v)*norm(w))break
      j++
    }
    const b=corners[j],d=distance(a,b)
    for(let t=.5*speed;t<d-.0001;t+=.5*speed)path.push(a.map((x,k)=>x+(b[k]-x)*t/d))
    path.push(b.slice())
    i=j
  }
  return path
}
export function regenerate(s,probe,fast=false){
  const [first,second]=s.links,gate=second.kind==='gate'
  const section=gate?s.truth.length:s.truth.findIndex(q=>q.category===second.kind)
  const a=s.truth.slice(0,s.crossed[0]).map(q=>q.point)
  const b=s.truth.slice(s.crossed[0]-1,section).map(q=>q.point)
  const points=flat(a,fast?2:.84)
  if(!fast)for(let i=0;i<4;i++)points.push(a.at(-1).slice())
  points.push(...flat(b,fast?2:.98))
  const hit=probe(s.origin,points)
  if(!hit||hit.crossings!==(gate?2:1)||hit.hits[0].bankId!==bank(first)||
    (gate&&hit.hits[1].bankId!==bank(second))||hit.paid!==(gate?second.to.paid:second.from.paid))return null
  const truth=[{...s.origin,h:0,step:[0,0]}]
  const push=(p,h,floor,category)=>{
    const point=p.slice(),step=vector(truth.at(-1).point,point)
    truth.push({point,h,floor,step,category})
  }
  const wait=n=>{for(let i=0;i<n;i++){
    const prev=truth.at(-1)
    push(prev.point,prev.h,prev.floor,'stop')
  }}
  wait(6)
  const base=truth.length
  for(const p of hit.points)push(p,0,s.origin.floor,'flat')
  const crossed=hit.hits.map(q=>base+q.index)
  if(!gate){
    const p=truth.at(-1).point,q=second.to.point,h=q[1]-p[1]
    const n=second.kind==='stairs'?Math.ceil(Math.hypot(distance(p,q),h)/(.77*.5)):
         s.crossed[1]-section+1
    for(let i=1;i<=n;i++)push(p.map((x,j)=>x+(q[j]-x)*i/n),i*h/n,second.to.floor,second.kind)
    crossed.push(truth.length-1)
    const walkout=flat(s.truth.slice(s.crossed[1]).map(r=>r.point),fast?2:.98)
    if(walkout.length){
      const end=probe(second.to,walkout)
      if(!end||end.crossings||end.paid!==second.to.paid)return null
      for(const x of end.points)push(x,h,second.to.floor,'flat')
    }
  }
  const exit=truth.length-1
  wait(8)
  return {origin:s.origin,links:s.links,truth,crossed,settled:crossed.slice(),exit}
}

export function observations(s,profile){
  return s.truth.map((v,i)=>{
    let [x,z]=v.step
    let h=v.h
    if(v.category==='elevator'||(profile==='stand'&&v.category==='escalator'))x=z=0
    const noisy=['drift','stand','run'].includes(profile)
    const t=noisy?.17*Math.sin(i/11)+.08*Math.sin(i/5):0
    const k=noisy?1+.09*Math.sin(i/7):1
    if(noisy)h+=.07*Math.sin(i/8)+.02*Math.sin(i*1.4)
    const delta=[k*(Math.cos(t)*x-Math.sin(t)*z),k*(Math.cos(t)*z+Math.sin(t)*x)]
    if(norm(delta)>1.5)throw Error('invalid generated walk')
    return {ms:500*i,delta,pressure:profile==='absent'?null:1000*Math.exp(-h/8434.5)}
  })
}
