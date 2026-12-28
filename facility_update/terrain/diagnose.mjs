import {writeFileSync} from 'node:fs'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {distance} from '../surface.mjs'
import {terrain,walkGrid,recogniseGate} from './model.mjs'
import {grade,read} from './measure.mjs'
import assert from 'node:assert/strict'

// Offline diagnosis. Inspect the most likely preceding state on failure only.
function explain(row,tracker,prev,signal){
  if(!prev)return 'start'
  const {grid,probe,map}=row
  const {w}=prev
  const [dx,dz]=signal.delta
  const d=Math.hypot(dx,dz),h=tracker.h.at(-1)
  if(prev.ride&&d)return 'movementDuringCabin'
  if(!d&&Math.abs(h-w.point[1])>.30){
    const floor=grid.level(w.i)
    const lifts=map.links.filter(l=>l.kind==='elevator'&&l.from.floor===floor&&
       l.from.paid===(w.paid>=0)&&distance(l.from.point,w.point)<=1.5)
    if(!lifts.length)return 'noLiftInRange'
    if(!lifts.some(l=>l.directionKnown&&l.eligible))return 'nonEligibleLift'
    if(prev.openFlight||prev.gate||prev.transit)return 'pendingBeforeLift'
    if(lifts.some(l=>tracker.flights.some(f=>f.from.floor===l.from.floor&&distance(l.from.point,f.from.point)<2.5&&
       Math.sign(f.to.point[1]-f.from.point[1])===Math.sign(l.to.point[1]-l.from.point[1]))))return 'otherFacilityNearLift'
    return 'cabinConstraints'
  }
  const q=walkGrid(grid,w,{dx,dz,d})
  if(!q){
    const test=grid.walk(w,dx,dz,d)
    if(grid.manualRun?.[test.i])return 'unknownDirection'
    if(Math.abs(test.point[1]-w.point[1])>.30)return 'verticalGap'
    return 'motionBlocked'
  }
  if(Math.abs(q.point[1]-h)>.30)return 'heightMismatch'
  if((w.paid>=0)!==(q.paid>=0)&&!recogniseGate(grid,map,probe,w,q))return 'gateWithoutCertificate'
  if(prev.gate)return 'pendingFare'
  return 'other'
}

export async function diagnose(){
  const a=read('summary.json')
  const ids=Object.keys(a.stations).filter(id=>Object.values(a.stations[id]).some(v=>!v[9]))
  const selected=ids.filter(id=>['clean_normal','clean_elevator'].some(k=>a.stations[id][k]&&!a.stations[id][k][9]))
  const report={}
  await visitSet(root,row=>{
    const {grid,origin,probe,map,mode,observations,truth}=row
    const k='clean_'+mode,ref=a.stations[map.station][k]
    if(ref[9])return
    const T=terrain(grid)
    const tracker=new T(map,origin,prior,probe)
    let first=null,at=null,lastKnown=0,closest=null
    const path=observations.map(({ms,pressure,delta},i)=>{
      const prev=tracker.beam[0]
      const sample={ms,delta:delta.slice(),pressure}
      const r=tracker.step(sample)
      if(!tracker.beam.length&&!first){
        first=explain(row,tracker,prev,sample)
        at=i
        const old=truth[lastKnown]
        if(old&&prev)closest=distance(prev.w.point,old.point)<.2
      }
      if(truth[i])lastKnown=i
      return r
    })
    const scores=grade(row,path)
    assert.equal(scores.hit5,ref[5]);assert.equal(scores.end5,0)
    const tail=tracker.beam[0]
    const reason=first??(tail?.ride?'inCabin':tail?.gate?'fare':tail?.transit?'floorUnsettled':'lowAgreement')
    report[map.station+'_'+mode]={reason,at,lastPoseNear:closest,unverified:row.events.filter(e=>!e.link).map(e=>e.kind),
        labelOnFlat:!!row.evidence.levelAtSameHeight,manual:!!row.evidence.manualRun}
  },{ids:selected})
  assert.equal(Object.keys(report).length,13)
  return report
}
if(process.argv.includes('--diagnose-terrain')){
  const report=await diagnose()
  writeFileSync(new URL('failures.json',import.meta.url),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
  for(const [k,v] of Object.entries(report))console.log(k,v.reason,v.at,v.lastPoseNear,v.unverified)
}
