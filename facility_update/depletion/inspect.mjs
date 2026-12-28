import assert from 'node:assert/strict'
import {contact,project} from '../contact/model.mjs'
import {Retrace,adjust} from '../retrace/model.mjs'
import {recogniseGate} from '../terrain/model.mjs'
import {distance} from '../surface.mjs'

const paid=w=>w.paid>=0
const fork=t=>Object.assign(Object.create(Object.getPrototypeOf(t)),t,{h:t.h.slice(),beam:t.beam.slice()})
const biases=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]]
export const inc=(s,key,n=1)=>s[key]=(s[key]??0)+n
export const mark=(s,k,v)=>inc(s[k]??={},v)
const bundle=a=>[...new Set(a)].sort().join('+')
const metric=(s,k,v)=>{assert.ok(Number.isFinite(v));((s.metrics??={})[k]??=[]).push(v)}
export function finish(s){
  for(const [k,a] of Object.entries(s.metrics??{})){
    a.sort((x,y)=>x-y)
    const p=x=>Math.round(a[Math.floor((a.length-1)*x)]*1000)/1000
    s.metrics[k]={n:a.length,p10:p(.1),p50:p(.5),p90:p(.9)}
  }
}

// The live tracker is untouched. Keep its original snapshots only if the
// recovery returned no usable alternative, then audit them off the live path.
export class Watch extends Retrace{
  constructor(input){super(input,contact)}
  recover(){
    const r=super.recover()
    if(!r)this.failed=this.history.slice()
    return r
  }
}

export function rejected(grid,start,v){
  const n=Math.ceil(v.d/grid.pitch),dx=v.dx/n,dz=v.dz/n
  let w=start,changes=0,loss=0
  for(let j=0;j<n;j++){
    const q=grid.walk(w,dx,dz,v.d/n)
    if(grid.manualRun?.[q.i])return 'grid.manual'
    if(Math.abs(q.point[1]-w.point[1])>.30)return 'grid.verticalGap'
    const diff=Math.hypot(q.point[0]-w.point[0]-dx,q.point[2]-w.point[2]-dz)
    if(diff>.001)loss+=diff
    if(paid(q)!==paid(w)&&++changes>1)return 'fare.multi'
    w=q
  }
  assert.ok(loss>0)
  if(changes)return 'fare.contact'
  if(grid.level(start.i)!==grid.level(w.i))return 'level.contact'
  if(!!start.transferred!==!!w.transferred)return 'fare.transfer'
  const dot=(w.point[0]-start.point[0])*v.dx+(w.point[2]-start.point[2])*v.dz
  if(dot<.25*v.d*v.d)return distance(start.point,w.point)<1e-6?'grid.stopped':'grid.short'
  if(loss>Math.max(grid.pitch,.75*v.d))return 'grid.loss'
  throw Error('project rejection not reproduced')
}

function why(grid,t,p,v,h){
  const r=project(grid,p.w,v)
  if(!r)return rejected(grid,p.w,v)
  const {w,loss}=r,dy=Math.abs(w.point[1]-h)
  if(.8*(p.drag??0)+loss>4*grid.pitch)return 'drag.excess'
  if(dy>.45)return 'height.large'
  if(p.hold&&dy>.30)return 'height.repeat'
  const level=grid.level(w.i)
  if(!level)return 'level.unknown'
  if(paid(w)!==paid(p.w)){
    if(p.gate)return 'fare.recross'
    if(dy>.30)return 'fare.height'
    if(!recogniseGate(grid,t.map,t.probe,p.w,w))return 'fare.aperture'
  }
  if(p.gate&&dy<=.30&&distance(p.gate.point,w.point)>=p.gate.margin){
    if(p.gate.link.to.paid!==paid(w))return 'fare.side'
    if(p.gate.link.to.floor!==level)return 'fare.floor'
  }
  throw Error('Lost a valid offspring')
}

function lift(grid,t,p,h){
  if(p.gate||p.transit||p.openFlight)return 'pending'
  let stage=0,key='noMatchingFloor'
  const fail=(i,k)=>{if(i>stage){stage=i;key=k}}
  const a={point:p.w.point,floor:grid.level(p.w.i),paid:paid(p.w)}
  for(const l of p.ride?[p.ride.l]:t.lifts){
    if(l.from.floor!==a.floor||l.from.paid!==a.paid||l.to.paid!==a.paid)continue
    const sign=Math.sign(l.to.point[1]-l.from.point[1])
    if(!sign||(l.to.point[1]-h)*sign<-.45){fail(1,'overshoot');continue}
    if(!p.ride){
      if((h-l.from.point[1])*sign<.45){fail(2,'rise');continue}
      if(Math.abs(a.point[1]-l.from.point[1])>.30){fail(3,'height');continue}
      if(distance(a.point,l.from.point)>1.5){fail(4,'distance');continue}
      const q=t.probe(a,[l.from.point])
      if(!q||q.crossings||q.paid!==a.paid||distance(q.point,l.from.point)>.03){fail(5,'probe');continue}
      if(t.flights.some(f=>f.from.floor===a.floor&&distance(f.from.point,l.from.point)<2.5&&
        Math.sign(f.to.point[1]-f.from.point[1])===sign)){fail(6,'flightConflict');continue}
    }else if((h-p.ride.h)*sign<-.45){fail(7,'reverse');continue}
    if((p.ride?.n??0)+1>=120){fail(8,'timeout');continue}
    const i=grid.nearest(l.to.point,.34)
    if(i<0||grid.level(i)!==l.to.floor||distance(grid.xyz(i),l.to.point)>grid.pitch*.75||
      Math.abs(grid.xyz(i)[1]-l.to.point[1])>.30){fail(9,'landing');continue}
    throw Error('Lost a valid lift')
  }
  return key
}

// Re-execute the terminal half second using exactly the branches that
// survived until then. Do not alter projections of the original estimates.
export function terminal(grid,entry,stats,context){
  const {before,s,raw}=entry,t=fork(before)
  const proposals=new Map(before.beam.map(p=>[p,[]]))
  const move=t.move
  t.move=function(p,v,h,add){
    proposals.get(p).push([v,h])
    return move.call(this,p,v,h,add)
  }
  assert.deepEqual(t.step(s),raw)
  assert.equal(t.beam.length,0)
  const union=[],cabin=[]
  for(const [p,vs] of proposals){
    const failures=vs.map(([v,h])=>why(grid,t,p,v,h))
    if(Math.hypot(...s.delta)<1e-8){
      const why=lift(grid,t,p,t.h.at(-1))
      cabin.push(why)
      mark(stats,'cabinCheck',why)
      if(p.ride)failures.push('lift.'+why)
    }
    if(!failures.length)failures.push(p.ride?'lift.horizontal':'motion.noAdmissibleStep')
    for(const reason of failures)mark(stats,'proposals',reason)
    const group=bundle(failures.map(f=>f.split('.')[0]))
    mark(stats,'parents',group)
    if(!union.length)mark(stats,'best',group)
    union.push(...group.split('+'))
  }
  if(cabin.length)mark(stats,'cabinWalks',bundle(cabin))
  const all=bundle(union)
  mark(stats,'family',all)
  mark(stats,'contextFamily',context+'/'+all)
  mark(stats,'width',before.beam.length)
  return all
}

export function recovery(history,prior,stats,ambiguous){
  mark(stats,'window',history.length)
  if(!history.some(h=>Math.hypot(...h.s.delta)>0)){
    assert.equal(ambiguous,false)
    mark(stats,'outcome','noMotion')
    return 'noMotion'
  }
  const valid=[]
  for(const [a,b] of biases){
    const t=fork(history[0].before)
    let r,d=0,why=null
    for(const [j,{s,raw}] of history.entries()){
      const obs=adjust(s,prior,a,b)
      if(!obs){why='tooFast';break}
      r=t.step(obs)
      const last=j===history.length-1
      if(!t.beam.length){why=last?'emptyNow':'emptyEarlier';break}
      if(last)break
      if(r.event){why='retroactiveEvent';break}
      if(!raw.pending&&!r.pending&&(raw.floor!==r.floor||raw.paid!==r.paid)){why='rewriteFloorOrFare';break}
      if(!raw.pending){
        const diff=distance(raw.point,t.beam[0].w.point)
        if(diff>2.5){why='rewritePosition';break}
        d+=diff*diff
      }
    }
    if(!why)valid.push({q:t.beam[0],event:r.event?.directionId,cost:a*a+b*b+d/history.length})
    mark(stats,'attempts',why??'candidate')
    mark(stats,'bias',(!a?'speed':!b?'angle':'both')+'/'+(why??'candidate'))
  }
  mark(stats,'valid',valid.length)
  if(!valid.length){
    assert.equal(ambiguous,false)
    mark(stats,'outcome','allRejected')
    return 'allRejected'
  }
  assert.ok(ambiguous)
  valid.sort((a,b)=>a.cost-b.cost)
  const best=valid[0],q=best.q
  const reasons=new Set()
  for(const {q:p,event} of valid.slice(1)){
    if(p.key!==q.key)reasons.add('history')
    if(p.level!==q.level)reasons.add('level')
    if(p.w.paid!==q.w.paid)reasons.add('fare')
    if(distance(p.w.point,q.w.point)>2.5)reasons.add('distance')
    if(event!==best.event)reasons.add('event')
  }
  assert.ok(reasons.size)
  mark(stats,'disagreement',bundle([...reasons]))
  mark(stats,'outcome','disagree')
  return 'disagree'
}

export function errors(row,obs,path,i,entry,stats){
  const {before,s}=entry,top=before.beam[0]
  for(const [k,x] of Object.entries({seconds:i/2,dragM:top.drag??0,contacts:top.touched??0,
    yawStateDeg:Math.abs(top.a)*before.prior.angle_rad*180/Math.PI,
    speedStatePct:100*Math.abs(Math.exp(top.k*before.prior.speed_log)-1)}))metric(stats,k,x)
  const ref=row.truth[i-1],cur=row.truth[i]
  if(ref){
    const errors=before.beam.map(p=>distance(p.w.point,ref.point))
    metric(stats,'bestM',errors[0])
    metric(stats,'nearestM',Math.min(...errors))
    metric(stats,'priorHeightM',Math.abs(top.w.point[1]-before.h.at(-1)))
    mark(stats,'priorMatches',ref.floor!==top.level?'wrongFloor':errors[0]<=5?'within5':'far')
    mark(stats,'priorPaid',ref.paid===paid(top.w))
    const shown=path.at(-1)
    mark(stats,'lastOutput',shown.pending?'pending':shown.floor!==ref.floor?'wrongFloor':
      distance(shown.point,ref.point)<=5?'within5':'far')
  }
  if(cur)metric(stats,'pressureErrorM',Math.abs(before.origin-8434.5*Math.log(s.pressure/before.ref)-cur.point[1]))
  let dx=0,dz=0
  for(let j=0;j<i;j++){
    dx+=obs[j].delta[0]-row.observations[j].delta[0]
    dz+=obs[j].delta[1]-row.observations[j].delta[1]
  }
  metric(stats,'cumulativeInputErrorM',Math.hypot(dx,dz))
  const [x,z]=row.observations[i].delta,r=Math.hypot(x,z)
  if(r>0){
    for(const [k,[u,v]] of [['input',obs[i].delta],['filtered',s.delta]]){
      metric(stats,k+'YawDeg',Math.abs(Math.atan2(x*v-z*u,x*u+z*v))*180/Math.PI)
    }
    metric(stats,'stepPct',100*Math.abs(Math.hypot(...s.delta)/r-1))
  }
}
