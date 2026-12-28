import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Guarded} from './guarded.mjs'
import {stations} from './stations.mjs'
import {home as here,read,open,sources,files} from './prepare.mjs'
import {advance,distance} from './surface.mjs'
import {profiles,signal} from './scenes.mjs'
const prior=read('calibration.json').prior
const bank=l=>l.bankId??l.physicalId
export function evaluate(map,s,profile,probe){
  const input=signal(s,profile),ref=s.link
  const filter=new Guarded(map,s.origin,prior,probe)
  const track=[],events=[]
  let p=s.origin.point.slice()
  const heights=[...new Map(map.links.flatMap(l=>[l.from,l.to]).map(e=>[e.floor,e.point[1]])).entries()]
  let law=s.origin.floor
  for(const [i,x] of input.entries()){
    const est=filter.step(x)
    if(est.event)events.push({link:est.event,i})
    p=advance(p,x.delta)
    // Separate barometry-only nearest-level reference for floor diagnostics.
    if(x.pressure){
      const y=s.origin.point[1]-8434.5*Math.log(x.pressure/input[0].pressure)
      law=heights.reduce((a,b)=>Math.abs(a[1]-y)<=Math.abs(b[1]-y)?a:b)[0]
    }
    track.push({est,raw:p,law})
  }
  const same=({link:l})=>bank(l)===bank(ref)&&l.kind===ref.kind&&
      l.from.floor===ref.from.floor&&l.to.floor===ref.to.floor&&l.from.paid===ref.from.paid&&l.to.paid===ref.to.paid
  const expected=!s.negative&&ref.eligible
  const match=expected&&events.length===1&&same(events[0])&&events[0].i>=s.crossed
  const wrong=events.some(ev=>s.negative||!same(ev)||ev.i<s.crossed)||events.length>1
  const counts={cases:1,eligible:+expected,signals:+!!events.length,correct:+match,
    wrong:+wrong,unsupportedCommit:+(events.length>0&&!expected),early:+events.some(e=>e.i<s.crossed),
    held:+!events.length,multi:+(events.length>1),missingEvent:+(expected&&!match),
    directionError:+events.some(e=>expected&&bank(e.link)===bank(ref)&&!same(e)),
    other:+events.some(e=>bank(e.link)!==bank(ref))}
  const res=(i)=>{
    const y=s.truth[i],{est:e,raw:r,law}=track[i]
    const raw=distance(r,y.point),d=distance(e.point,y.point)
    const known=!e.pending,sameFloor=e.floor===y.floor&&known,uncorrected=law===y.floor
    const a=raw<=5&&sameFloor,b=d<=5&&sameFloor
    return {n:1,raw3:+(raw<=3&&uncorrected),raw5:+(raw<=5&&uncorrected),rawFloor:+uncorrected,
      control3:+(raw<=3&&sameFloor),control5:+a,corrected3:+(d<=3&&sameFloor),corrected5:+b,
      lost:+(a&&!b),fixed:+(!a&&b),floorError:+(!sameFloor&&known),pending:+!known,
      xyError:+(sameFloor&&d>5),rawCm:Math.round(100*raw),correctedCm:Math.round(100*d)}
  }
  let drift=false,recovered=false,failure=false
  for(let i=s.settled;i<track.length;i++){
    const e=res(i)
    if(e.corrected5&&failure)recovered=true
    if(!e.corrected5)failure=true
    if(e.xyError)drift=true
    for(const [k,v] of Object.entries(e))counts[k]=(counts[k]??0)+v
  }
  counts.recovered=+recovered;counts.anyFailure=+failure;counts.anyDrift=+drift
  for(const [k,v] of Object.entries(res(track.length-1)))counts['end_'+k]=v
  counts.absoluteShiftCm=Math.round(100*track.reduce((n,r)=>n+r.est.correction,0))
  const rejoin=track.filter(r=>r.est.rejoin)
  counts.rejoined=rejoin.length
  counts.rejoinWrong=+rejoin.some(q=>!s.negative||!same({link:q.est.rejoin})||q.est.ms<s.settled*500)
  return counts
}
export function add(group,k,x){
  const a=group[k]??={}
  for(const [key,v] of Object.entries(x))a[key]=(a[key]??0)+v
}
