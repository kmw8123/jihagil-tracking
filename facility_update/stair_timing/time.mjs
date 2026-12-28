import assert from 'node:assert/strict'
import {gap,reference} from '../turn_reference/reference.mjs'
import {distance,norm,vector} from '../surface.mjs'

// Table 1. Horizontal metres per second in free flow, not slope speed.
export const speeds={mean:{up:.63,down:.73},mode:{up:.48,down:.58}}
export function direction(l){
  const h=l.to.point[1]-l.from.point[1]
  assert.ok(Math.abs(h)>.01)
  return h>0?'up':'down'
}
export function appFrames(row,{start,end,link},{api,engine}){
  const entry=row.truth[start],axis=vector(link.from.point,link.to.point)
  assert.ok(norm(axis)>.15)
  const delta=axis.map(v=>v/norm(axis))
  const s=api.nearby(engine,{p:entry.point,floor:entry.floor,paid:entry.paid,crossings:0},'steps',undefined,delta)
  assert.ok(s&&s.id===link.id&&s.link.kind==='stairs'&&s.to.floor===link.to.floor)
  assert.ok(link.eligible&&link.directionKnown&&!link.simulationOnly&&!link.observationOnly)
  let t=0
  const frames=[entry.point.slice()]
  while(t<1){
    // Exactly the original core_surface animation: 30 frames per second,
    // half the app's nominal speed, 15 frames between observations.
    const f=api.rideFrame({s,t,start:entry.point},1/60,delta)
    assert.ok(f.t>t&&!f.back&&frames.length<2000&&gap(frames.at(-1),f.p)<.42)
    frames.push(f.p.slice())
    t=f.t
  }
  assert.equal(Math.ceil((frames.length-1)/15),end-start)
  assert.ok(gap(frames.at(-1),row.truth[end].point)<1e-7)
  return frames
}

// Keep the original frame geometry, including any bends. Use cumulative XZ
// distance as the new clock. Never silently bridge a vertical-only jump.
export function resample(frames,v){
  assert.ok(frames.length>1&&Number.isFinite(v)&&v>0)
  let length=0
  const knots=[{p:frames[0],d:0}]
  for(let i=1;i<frames.length;i++){
    const p=frames[i],d=distance(p,frames[i-1])
    assert.ok(p.every(Number.isFinite)&&Number.isFinite(d))
    if(d<1e-10){
      assert.ok(gap(p,frames[i-1])<1e-7,'unresolved vertical-only frame')
      continue
    }
    length+=d
    knots.push({p,d:length})
  }
  assert.ok(length>.15)
  const seconds=length/v,n=Math.ceil(seconds*2-1e-10),samples=[]
  let j=1,prev=frames[0]
  // A partial final observation reaches the exact end. The residual fraction
  // of the sample is spent there. Do not move a post-stair marker backwards.
  for(let i=1;i<=n*15;i++){
    const d=Math.min(length,v*i/30)
    while(j<knots.length-1&&knots[j].d<d)j++
    const a=knots[j-1],b=knots[j]
    const q=(d-a.d)/(b.d-a.d)
    assert.ok(q>=-1e-7&&q<=1+1e-7)
    const p=a.p.map((x,k)=>x+(b.p[k]-x)*q)
    assert.ok(distance(prev,p)<=v/30+1e-7&&gap(prev,p)<.42)
    if(i%15===0)samples.push(p)
    prev=p
  }
  assert.ok(gap(samples.at(-1),frames.at(-1))<1e-7)
  const lag=n/2-seconds
  assert.ok(lag>=-1e-8&&lag<.50000001)
  return {samples,seconds,lag,length}
}
export function prepare(row,site){
  const refs=reference(row,site)
  const sections=refs.spans.map(s=>({...s,frames:appFrames(row,s,site)}))
  assert.equal(sections.reduce((n,s)=>n+s.frames.length-1,0),refs.frames)
  return sections
}
export function retime(row,sections,profile){
  assert.ok(profile==='original'||Object.hasOwn(speeds,profile))
  const observations=[],truth=[],spans=[],index=new Map()
  const copy=i=>{
    index.set(i,observations.length)
    observations.push({...row.observations[i],ms:500*observations.length})
    truth.push(row.truth[i])
  }
  let next=0
  for(const sec of sections){
    const {start,end,link,frames}=sec
    while(next<=start)copy(next++)
    const current=observations.length-1,dir=direction(link)
    assert.equal(current,index.get(start))
    const data=profile==='original'?null:resample(frames,speeds[profile][dir])
    if(!data)while(next<=end)copy(next++)
    else{
      let prev=frames[0]
      for(const [i,point] of data.samples.entries()){
        const delta=vector(prev,point),ms=observations.length*500
        assert.ok(norm(delta)<=speeds[profile][dir]*.5+1e-6)
        const pressure=1000*Math.exp((row.origin.point[1]-point[1])/8434.5)
        observations.push({ms,delta,pressure})
        truth.push(i===data.samples.length-1?row.truth[end]:null)
        prev=point
      }
      index.set(end,observations.length-1)
      next=end+1
    }
    const last=observations.length-1
    const sum=observations.slice(current+1).reduce(([x,z],r)=>[x+r.delta[0],z+r.delta[1]],[0,0])
    assert.ok(gap(sum,vector(frames[0],frames.at(-1)))<1e-6)
    assert.ok(Math.abs(observations[last].pressure-row.observations[end].pressure)<1e-8)
    assert.equal(truth[last].floor,link.to.floor)
    spans.push({start:current,end:last,dir,link,lag:data?.lag??(last-current)*.5-(frames.length-1)/30})
  }
  while(next<row.observations.length)copy(next++)
  const events=row.events.map(e=>{
    const sample=index.get(e.sample)
    assert.ok(Number.isInteger(sample)&&truth[sample])
    assert.equal(truth[sample],row.truth[e.sample])
    return {...e,sample}
  })
  assert.equal(truth.length,observations.length)
  assert.equal(truth.filter(Boolean).length,row.truth.filter(Boolean).length)
  assert.ok(observations.every((r,i)=>r.ms===i*500))
  assert.deepEqual(events.filter(e=>e.kind==='stairs').map(e=>e.sample),spans.map(s=>s.end))
  if(profile==='original'){
    assert.deepEqual(observations,row.observations)
    assert.deepEqual(events,row.events)
  }
  return {truth,observations,events,spans}
}
