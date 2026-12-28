import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {visitSet} from '../surface_set/adapter.mjs'
import {root,predict,score} from '../surface_set/run.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {distance} from '../surface.mjs'
import {evaluate} from '../residual/measure.mjs'
import {terrain} from './model.mjs'

export const read=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
export function stream({map,grid,origin,probe,observations},factory=terrain){
  const M=factory(grid)
  const m=new M(map,origin,prior,probe)
  let zero=0,first=-1
  const path=observations.map(({ms,delta,pressure},i)=>{
    const r=m.step({ms,delta:delta.slice(),pressure})
    if(!m.beam.length){
      if(first<0)first=i
      zero++
    }
    return r
  })
  return {path,first,zero}
}
export function grade({truth,events},path){
  const p=[]
  for(const [i,r] of truth.entries())if(r){
    const s=path[i]
    p.push({pending:!s||s.pending||!s.point?.every(Number.isFinite)||s.floor==null,
      same:s?.floor===r.floor,d:s?.point?distance(s.point,r.point):Infinity})
  }
  const details={}
  score(details,{truth,events},path)
  const result=evaluate(p)
  assert.equal(result.hit5,details.ticks.hit5??0)
  const actual=path.flatMap((s,i)=>s.event?[{i,l:s.event}]:[])
  const rides=events.filter(e=>e.kind==='elevator')
  const lifts=actual.filter(q=>q.l.kind==='elevator')
  const liftOK=rides.length===lifts.length&&rides.every((r,i)=>r.link&&lifts[i].l.directionId===r.link.directionId&&lifts[i].i>=r.sample)
  const validEnd=!!details.final.hit5&&!details.final.paidError
  const end=validEnd&&!!details.singleEntryBank
  return {...result,walks:1,noCabinReference:truth.length-p.length,gate:details.singleEntryBank??0,
    gateEarly:details.earlyGate??0,rideEarly:+lifts.some((q,i)=>rides[i]&&q.i<rides[i].sample),
    gateWrong:+(!!actual.some(q=>q.l.kind==='gate')&&!details.singleEntryBank),
    falseRide:details.falseRide??0,end5:details.final.hit5??0,paidEnd:+validEnd,gateEnd:+end,
    fullEnd:+(end&&liftOK),hasRides:+!!rides.length,ordered:details.orderedRides??0,
    orderedDenom:details.identifiedRideWalks??0,
    proposedEscalators:actual.filter(e=>e.l.kind==='escalator').length,
    proposedStairs:actual.filter(e=>e.l.kind==='stairs').length}
}
export function paired(truth,a,b){
  let gained=0,lost=0
  for(const [i,x] of truth.entries())if(x){
    const ok=p=>!p[i].pending&&p[i].floor===x.floor&&distance(p[i].point,x.point)<=5
    const u=ok(a),v=ok(b)
    gained+=+(!u&&v);lost+=+(u&&!v)
  }
  return {gained,lost}
}
export async function measure(factory=terrain,ids=null,log=()=>{}){
  const totals={},stations={},control={},deltas={},termination={}
  const keys=['points','hit3','hit5','missed','end5','gate','gateEarly','ordered','fullEnd']
  let seed=65
  const adapter=await visitSet(root,row=>{
    const st=stations[row.map.station]??={}
    const name=row.mode
    const trialSeed=seed++
    for(const [cond,observations] of [['clean',row.observations],['drift',perturb(row.observations,trialSeed)]]){
      const k=cond+'_'+name
      const input={observations,grid:row.grid,map:row.map,probe:row.probe,origin:row.origin}
      const base=predict(input,false)
      const {path,first,zero}=stream(input,factory)
      const index=Math.floor(observations.length/2)
      if(trialSeed%10===5)assert.deepEqual(stream({...input,observations:observations.slice(0,index)},factory).path,path.slice(0,index))
      if(cond==='clean')score(control[name]??={},row,base)
      const gate=row.events.find(e=>e.kind==='gate')
      sum(termination,k,{empty:+(first>=0),beforeGate:+(first>=0&&first<gate.sample),zero})
      const left=grade(row,base),right=grade(row,path)
      sum(totals,k+'_old',left);sum(totals,k+'_new',right)
      st[k]=keys.flatMap(f=>[left[f],right[f]])
      const q=paired(row.truth,base,path)
      assert.equal(q.gained-q.lost,right.hit5-left.hit5)
      sum(deltas,k,{...q,up:+(left.hit5<right.hit5),down:+(left.hit5>right.hit5)})
    }
  },{ids,progress:r=>{if(r.stations.visited%10===0)log(r.stations.visited)}})
  if(!ids){
    const anchor=read('../surface_set/result.json')
    assert.deepEqual(control,anchor.models.Consensus)
    assert.deepEqual(adapter,anchor.adapter)
    assert.equal(Object.keys(stations).length,99)
  }
  return {synthetic:true,fieldVerified:false,seedStart:65,seedEnd:seed-1,
    keys:keys.flatMap(k=>[k+'_old',k+'_new']),totals,deltas,termination,stations}
}
if(process.argv.includes('--terrain')){
  const d=await measure(terrain,null,n=>console.log('stations',n))
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
  for(const [k,r] of Object.entries(d.totals))console.log(k,r.points,r.hit3,r.hit5,r.missed,r.gate,r.gateEarly,r.end5,r.fullEnd,r.ordered)
  console.log(d.termination)
}
