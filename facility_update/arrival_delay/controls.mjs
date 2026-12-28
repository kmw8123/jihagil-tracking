import assert from 'node:assert/strict'
import {distance,norm,vector} from '../surface.mjs'
import {gap} from '../turn_reference/reference.mjs'
const unit=v=>v.map(x=>x/norm(v))

// Offline branch construction only. Inputs up to cut stay byte-for-byte
// unchanged. The tracker cannot see whether a branch or a real trip follows.
function branch(row,cut,name){
  const input=row.observations.slice(0,cut+1)
  const push=(delta,pressure)=>input.push({ms:input.length*500,delta,pressure})
  const hold=n=>{for(let i=0;i<n;i++)push([0,0],input.at(-1).pressure)}
  return {input,cut,name,push,hold}
}
function reverse(row,refs,span,site,cut,name,pause){
  const {start,link}=span,{api,engine}=site
  const eligible=row.map.links.filter(l=>l.kind==='stairs'&&l.id===link.id&&l.from.floor===link.to.floor&&
    l.to.floor===link.from.floor&&l.eligible&&l.directionKnown&&!l.observationOnly&&!l.simulationOnly)
  if(eligible.length!==1)return
  const p=refs.timeline[start]
  const u=unit(vector(link.from.point,link.to.point))
  const s=api.nearby(engine,{floor:p.floor,paid:p.paid,p:p.point,crossings:0},'steps',undefined,u)
  assert.ok(s&&s.id===link.id)
  const v=u.map(x=>-x)
  let t=refs.timeline[cut].t
  const remaining=span.length*(1-t)
  if(remaining<.001)return
  const path=branch(row,cut,name)
  path.remaining=remaining
  path.hold(pause)
  for(let i=cut;i>start;i--){
    let last=refs.timeline[i].point
    for(let k=0;k<15;k++){
      const frame=api.rideFrame({s,t,start:p.point},1/60,v)
      assert.ok(frame.t<=t&&gap(frame.p,last)<.42)
      t=frame.t;last=frame.p
    }
    assert.ok(gap(last,refs.timeline[i-1].point)<1e-6,'Unproven reverse movement')
    path.push(row.observations[i].delta.map(x=>-x),row.observations[i-1].pressure)
  }
  assert.ok(t<1e-7)
  path.hold(10)
  return path
}

function parallel(row,refs,span,site){
  const {start,link}=span,{api,engine}=site
  const from=refs.timeline[start]
  const [x,z]=unit(vector(link.from.point,link.to.point))
  // Step sideways before turning parallel. Try both sides, always outside
  // the 0.58m automatic stair entrance. Only physically open corridors count.
  for(const run of [3,1.5,.75])for(const sign of [1,-1]){
    const side=[-sign*z,sign*x]
    const offset=.85
    let p={floor:from.floor,paid:from.paid,p:from.point,crossings:0}
    let valid=true
    const candidate=branch(row,start,'parallel')
    const reached=[]
    for(const [axis,d] of [[side,offset],[[x,z],run]]){
      const n=Math.ceil(d/.10)
      let origin=p.p
      for(let j=1;j<=n;j++){
        if(api.nearby(engine,p,'steps',undefined,axis)){valid=false;break}
        const next=engine.walk(p,axis[0]*d/n,axis[1]*d/n)
        if(!next||next.crossings||next.paid!==from.paid||next.floor!==from.floor||
          distance(p.p,next.p)>d/n+.00001){valid=false;break}
        p=next
        if(j===n||j%5===0){
          reached.push(p.p)
          candidate.push(vector(origin,p.p),row.observations[start].pressure)
          origin=p.p
        }
      }
      if(!valid)break
    }
    if(!valid)continue
    const check=row.probe(from,reached)
    if(!check||check.crossings||check.paid!==from.paid||gap(check.point,p.p)>1e-5)continue
    candidate.run=run
    candidate.hold(10)
    return candidate
  }
}

// A true landing and a hold just short of the landing can produce very
// similar pressures. Contrast them on exactly the same incoming prefix.
function shortStop(row,refs,span,site){
  const {link,start,end,length}=span
  const {engine,api}=site
  const a=refs.timeline[start],u=unit(vector(link.from.point,link.to.point))
  const s=api.nearby(engine,{floor:a.floor,paid:a.paid,p:a.point,crossings:0},'steps',undefined,u)
  assert.ok(s&&s.id===link.id)
  const t=1-.10/length
  let cut=end-1
  while(cut>start&&refs.timeline[cut].t>=t)cut--
  if(cut<=start)return
  const prev=refs.timeline[cut],dt=(t-prev.t)*Math.max(3,length)/3
  const frame=api.rideFrame({s,t:prev.t,start:a.point},dt,u)
  assert.ok(!frame.done&&Math.abs(t-frame.t)<1e-7)
  const b=branch(row,cut,'shortStop')
  const p=1000*Math.exp((row.origin.point[1]-frame.p[1])/8434.5)
  const delta=vector(prev.point,frame.p)
  assert.ok(norm(delta)<=1.5)
  b.push(delta,p)
  b.hold(10)
  return b
}
export const variants=['atEntry','midBack','nearBack','nearPauseBack','parallel','shortStop','trueStop']
export function controls(row,refs,span,site){
  const {start,end}=span
  const mid=start+Math.floor((end-start)/2)
  assert.ok(mid>start&&mid<end-1)
  const idle=branch(row,start,'atEntry')
  idle.hold(10)
  const landed=branch(row,end,'trueStop')
  landed.hold(10)
  return [idle,
    reverse(row,refs,span,site,mid,'midBack',0),
    reverse(row,refs,span,site,end-1,'nearBack',0),
    reverse(row,refs,span,site,end-1,'nearPauseBack',6),
    parallel(row,refs,span,site),shortStop(row,refs,span,site),landed].filter(Boolean)
}
