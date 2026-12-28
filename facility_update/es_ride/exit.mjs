import {distance,advance,shift,norm,vector,dot} from '../surface.mjs'

function check(start,target,probe){
  const r=probe(start,[start.point,target])
  return !r||r.crossings||r.paid!==start.paid||distance(r.point,target)>.05?null:
    {point:r.point,floor:start.floor,paid:r.paid}
}
const rotate=([x,y],a,b)=>[x*a-y*b,y*a+x*b]
export function walk(hit,obs,probe,expand=true){
  const outputs=[]
  if(!hit)return outputs
  const {a,b,lane}=hit
  let pool=null,prev=null,n=0
  for(const {ms,pressure,delta} of obs){
    if(ms<=hit.ms)continue
    if(!(pressure>250&&pressure<1150)||!delta.every(Number.isFinite)||norm(delta)>1.500001)break
    const d=rotate(delta,a,b)
    if(norm(d)>1.5)break
    if(!pool){
      if(!(norm(d)>.1))continue
      const initial=expand?[0,.5,-.5,1,-1]:[0]
      pool=initial.map(f=>{
        const p=shift(hit.point,lane.to.axis,f*norm(d))
        const s=check(hit,p,probe)
        return s&&{s,f}
      }).filter(Boolean)
    }
    pool=pool.map(({s,f})=>{
      const q=check(s,advance(s.point,d),probe)
      return q&&{s:q,f}
    }).filter(Boolean)
    if(!pool.length)break
    if(norm(d)>.1)n++
    if(n<2)continue
    for(const {s,f} of pool){
      if(!prev&&dot(vector(lane.to.point,s.point),lane.to.axis)<=0)continue
      if(prev&&(distance(prev.point,s.point)>1.5||!check(prev,s.point,probe)))continue
      outputs.push({...s,f,ms})
      prev=s
      break
    }
  }
  return outputs
}
