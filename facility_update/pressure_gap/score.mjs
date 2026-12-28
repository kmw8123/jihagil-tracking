import {distance} from '../surface.mjs'
const ok=(q,r,d=5)=>!!r&&!q.pending&&r.floor===q.floor&&distance(r.point,q.point)<=d
export const joint=(q,r)=>ok(q,r)&&q.paid===r.paid
export function sum(dest,obj){
  for(const [key,v] of Object.entries(obj)){
    if(!Number.isSafeInteger(v))throw Error('non-integer aggregate '+key)
    dest[key]=(dest[key]??0)+v
  }
}
function matches(e,l){
  if(e.kind!==l.kind)return false
  return e.kind==='gate'?e.bankIndex===l.bankIndex&&!l.from.paid&&!!l.to.paid:
    e.link.directionId===l.directionId
}
export function events(path,expected,target){
  const seen=new Set()
  const r={falseGate:0,falseRide:0,early:0,claimed:0,expected:expected.length,
    matched:0,matched5:0,target:+!!target,target5:0}
  for(const [i,{event:l}] of path.entries()){
    if(!l)continue
    r.claimed++
    const e=expected.find(q=>!seen.has(q)&&matches(q,l))
    if(!e||i<e.sample){
      if(e&&i<e.sample)r.early++
      if(l.kind==='gate')r.falseGate++
      else r.falseRide++
      continue
    }
    seen.add(e)
    r.matched++
    if(i-e.sample<=10){
      r.matched5++
      if(target===e)r.target5++
    }
  }
  return r
}
export function window(path,truth,from,until){
  const a=Math.max(0,from),b=Math.min(path.length,until)
  const q={any:0,two:0,known:0,ticks:0,hit:0}
  let streak=0
  for(let i=a;i<b;i++){
    q.ticks++
    q.known+=+!!truth[i]
    if(joint(path[i],truth[i])){
      q.hit++
      q.any=1
      if(++streak>=2)q.two=1
    }else streak=0
  }
  return q
}
export function score(row,path,trial){
  const {truth}=row
  const {j,n,target}=trial
  const end=j+n
  const r={runs:1,ticks:path.length,gap:n,unlabeled:0,miss:0,missKnown:0,hit3:0,hit5:0,
    end5:+joint(path.at(-1),truth.at(-1)),gapHit:0,gapClaim:0,afterHit:0,afterTicks:0,afterWrongFloor:0,
    ...events(path,row.events,target)}
  for(let i=0;i<path.length;i++){
    const q=path[i],t=truth[i]
    if(i>=j&&i<end){
      r.gapHit+=+(!q.pending)
      r.gapClaim+=+!!q.event
    }
    r.unlabeled+=+!t
    r.miss+=+q.pending
    r.missKnown+=+(q.pending&&!!t)
    r.hit3+=+ok(q,t,3)
    r.hit5+=+ok(q,t)
    if(i>=end){
      r.afterTicks++
      r.afterHit+=+ok(q,t)
      r.afterWrongFloor+=+(!q.pending&&!!t&&q.floor!==t.floor)
    }
  }
  if(r.gapClaim||r.gapHit)throw Error('reported during outage')
  const named=(name,start,until)=>{
    for(const [k,v] of Object.entries(window(path,truth,start,until)))r[name+'_'+k]=v
  }
  named('before',j-10,j)
  named('resume',end,end+10)
  if(target){
    named('preLanding',target.sample-10,target.sample)
    named('landing',target.sample,target.sample+11)
  }
  return r
}
