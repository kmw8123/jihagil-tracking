import assert from 'node:assert/strict'
import {terrain,walkGrid,recogniseGate} from '../terrain/model.mjs'
import {distance} from '../surface.mjs'
const paid=w=>w.paid>=0
const inc=(s,k)=>s[k]=(s[k]??0)+1
const bin=(x,...bounds)=>bounds.find(b=>x<=b)??'over'

// Evaluate only *after* the unmodified step has discarded every hypothesis.
// Keep its branch order so that each attempted displacement has one cause.
export function walkReason(grid,w,v){
  const official=walkGrid(grid,w,v)
  if(official)return {w:official}
  const n=Math.ceil(v.d/grid.pitch),dx=v.dx/n,dz=v.dz/n
  let crossings=0
  for(let i=0;i<n;i++){
    const q=grid.walk(w,dx,dz,v.d/n)
    if(grid.manualRun?.[q.i])return {why:'grid.manual'}
    if(Math.abs(q.point[1]-w.point[1])>.30)return {why:'grid.verticalGap'}
    if(Math.hypot(q.point[0]-w.point[0]-dx,q.point[2]-w.point[2]-dz)>.001)
      return {why:distance(q.point,w.point)<1e-6?'grid.stopped':'grid.partial'}
    if(paid(q)!==paid(w)&&++crossings>1)return {why:'grid.multiFare'}
    w=q
  }
  throw Error('Unexplained walkGrid rejection')
}

function reject(grid,m,p,v,h){
  const {w,why}=walkReason(grid,p.w,v)
  if(why)return why
  const dy=Math.abs(w.point[1]-h)
  if(dy>.45)return 'height.large'
  if(p.hold&&dy>.30)return 'height.repeated'
  const floor=grid.level(w.i)
  if(!floor)return 'floor.unknown'
  if(paid(w)!==paid(p.w)){
    if(p.gate)return 'gate.recross'
    if(dy>.30)return 'gate.height'
    if(!recogniseGate(grid,m.map,m.probe,p.w,w))return 'gate.unverified'
  }
  if(p.gate&&dy<=.30&&distance(p.gate.point,w.point)>=p.gate.margin){
    if(p.gate.link.to.paid!==paid(w))return 'gate.side'
    if(p.gate.link.to.floor!==floor)return 'gate.floor'
  }
  throw Error('A move should have survived')
}

// First failed cabin guard per link, then the furthest stage reached over
// all links. A stationary pedestrian can try a cabin as well as a normal step.
function cabin(grid,m,p,h){
  if(p.gate||p.transit||p.openFlight)return 'pending'
  let last='noCompatibleFloor',stage=0
  const record=(n,k)=>{if(n>stage){last=k;stage=n}}
  const from={floor:grid.level(p.w.i),paid:paid(p.w),point:p.w.point}
  for(const l of p.ride?[p.ride.l]:m.lifts){
    if(l.from.floor!==from.floor||l.from.paid!==from.paid||l.to.paid!==from.paid)continue
    const sign=Math.sign(l.to.point[1]-l.from.point[1]),target=(l.to.point[1]-h)*sign
    if(!sign||target<-.45){record(1,'overshoot');continue}
    if(!p.ride){
      if((h-l.from.point[1])*sign<.45){record(2,'rise');continue}
      if(Math.abs(from.point[1]-l.from.point[1])>.30){record(3,'sourceHeight');continue}
      if(distance(from.point,l.from.point)>1.5){record(4,'distance');continue}
      const q=m.probe(from,[l.from.point])
      if(!q||q.crossings||q.paid!==from.paid||distance(q.point,l.from.point)>.03){record(5,'doorProbe');continue}
      if(m.flights.some(f=>f.from.floor===from.floor&&distance(f.from.point,l.from.point)<2.5&&
        Math.sign(f.to.point[1]-f.from.point[1])===sign)){record(6,'flightConflict');continue}
    }else if((h-p.ride.h)*sign<-.45){record(7,'reverse');continue}
    const n=(p.ride?.n??0)+1
    if(n>=120){record(8,'timeout');continue}
    const i=grid.nearest(l.to.point,.34)
    if(i<0||grid.level(i)!==l.to.floor||distance(grid.xyz(i),l.to.point)>grid.pitch*.75||
      Math.abs(grid.xyz(i)[1]-l.to.point[1])>.30){record(9,'landing');continue}
    throw Error('A ride should have survived')
  }
  return last
}

function phase(row,i){
  const gate=row.events.find(q=>q.kind==='gate').sample
  const rides=row.events.filter(q=>q.kind==='elevator')
  const prior=row.truth[i-1],now=row.truth[i]
  const fare=i<gate?'before':i===gate?'at':'after'
  const gap=Math.abs(i-gate)
  const gateRange=gap===0?'at':(i<gate?'before':'after')+(gap<=4?'Near':'Far')
  const lift=!rides.length?'none':!now?'inside':!prior?'landing':
    rides.some(q=>q.sample<i)?'after':'before'
  let context
  if(!now)context='cabin'
  else if(!prior)context='landing'
  else if(i===gate)context='gate'
  else if(prior.floor!==now.floor)context='change'
  else if(Math.abs(prior.point[1]-now.point[1])>.005)context='sameLabelRise'
  else context='flat'
  return {fare,gateRange,lift,context}
}

function capture(row,i,parents,m,input){
  const {grid}=row,actual=row.truth[i-1],best=parents[0]
  assert.ok(best)
  const mvs=[],byParent=[],cabins=[],grouped=[]
  for(const p of parents){
    const calls=m.calls.get(p)??[]
    const fails=[]
    for(const [v,h] of calls){
      if(v)fails.push(reject(grid,m,p,v,h))
      else {
        const why=cabin(grid,m,p,h)
        cabins.push(why)
        if(p.ride)fails.push('lift.'+why)
      }
    }
    if(!fails.length)fails.push(p.ride?'lift.motionDuringRide':'motion.noProposal')
    mvs.push(...fails)
    const kinds=[...new Set(fails.map(q=>q.split('.')[0]))].sort()
    byParent.push(kinds.join('+'))
    grouped.push(...kinds)
  }
  const all=[...new Set(grouped)].sort().join('+')
  const {fare,gateRange,lift,context}=phase(row,i)
  const prior=m.h.at(-2)
  let dx=0,dz=0,d=0
  for(let j=0;j<i;j++){
    const a=input[j].delta,b=row.observations[j].delta
    dx+=a[0]-b[0];dz+=a[1]-b[1];d+=Math.hypot(...b)
  }
  const metrics={timeSeconds:i/2,walkedM:d,cumulativeNoise:Math.hypot(dx,dz)}
  const bins={width:parents.length,all,context,fare,lift,gateRange,best:byParent[0],
    contextCause:context+'/'+all,priorGate:best.gate?'pending':paid(best.w)?'paid':'outside',
    priorRide:best.ride?'inside':'outside'}
  if(actual){
    const errors=parents.map(p=>distance(p.w.point,actual.point))
    metrics.bestM=errors[0]
    metrics.minM=Math.min(...errors)
    metrics.priorHeightError=Math.abs(best.w.point[1]-prior)
    bins.bestM=bin(errors[0],.15,.5,1,2,5)
    bins.minM=bin(metrics.minM,.15,.5,1,2,5)
    bins.priorFareMatch=actual.paid===paid(best.w)
    bins.priorLevelMatch=actual.floor===best.level
  }
  return {bins,metrics,mvs,byParent,cabins}
}

export function diagnose(row,input,prior){
  // No truth or reference information enters the filter. Record arguments
  // by reference for the last tick only. Both handlers call the old model.
  class Observed extends terrain(row.grid){
    track(p,v,h){
      if(!this.calls.has(p))this.calls.set(p,[])
      this.calls.get(p).push([v,h])
    }
    move(p,v,h,add){this.track(p,v,h);super.move(p,v,h,add)}
    cabin(p,h,add){this.track(p,null,h);super.cabin(p,h,add)}
  }
  const model=new Observed(row.map,row.origin,prior,row.probe)
  let death=null,first=-1,zero=0
  const path=input.map(({ms,delta,pressure},i)=>{
    const before=model.beam
    model.calls=new Map()
    const result=model.step({ms,delta:delta.slice(),pressure})
    if(!model.beam.length){
      zero++
      if(first<0){
        first=i
        death=capture(row,i,before,model,input)
      }
    }else assert.equal(first,-1)
    return result
  })
  return {path,death,first,zero}
}

export function collect(result,d){
  if(!d)return
  for(const [k,v] of Object.entries(d.bins))inc(result[k]??={},String(v))
  for(const key of ['byParent','mvs','cabins'])for(const v of d[key])inc(result[key]??={},v)
  for(const [k,v] of Object.entries(d.metrics)){
    assert.ok(Number.isFinite(v))
    ;((result.metrics??={})[k]??=[]).push(v)
  }
}
export function summarize(result){
  for(const [k,a] of Object.entries(result.metrics??{})){
    a.sort((x,y)=>x-y)
    const quant=p=>Math.round(a[Math.floor((a.length-1)*p)]*1000)/1000
    result.metrics[k]={n:a.length,p10:quant(.1),p50:quant(.5),p90:quant(.9)}
  }
}
