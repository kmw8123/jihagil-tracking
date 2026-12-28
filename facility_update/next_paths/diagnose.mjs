import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {grade,read} from '../terrain/measure.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {contact} from '../contact/model.mjs'
import {Retrace} from '../retrace/model.mjs'
import {sample} from './measure.mjs'
const inc=(q,k,val=1)=>q[k]=(q[k]??0)+val

export function explain(t,r){
  if(!r.pending)return 'visible'
  const q=t.t.beam[0]
  if(!q)return 'empty'
  if(q.ride)return 'inLift'
  if(q.transit)return 'changingFloor'
  if(q.gate)return 'insideGate'
  if(q.hold)return 'height'
  if(t.v.wait.length)return 'queued_'+t.v.wait[0].link.kind
  return 'insufficientAgreement'
}
const band=n=>n<0?'before':n===0?'at':'after'
export async function diagnose(log=()=>{}){
  const ref=read('../next_paths/summary.json')
  const totals={},causes={},end={},early=[],empty={},distress={},context={}
  let i=0,block=[]
  await visitSet(root,row=>{block.push(row)},{perMode:5,progress:q=>{
    for(const row of sample(block)){
      const {grid,map,probe,origin,mode,events,truth}=row
      const obs=perturb(row.observations,4001+i++)
      const t=new Retrace({grid,map,probe,origin,prior},contact)
      const gate=events.find(e=>e.kind==='gate').sample
      const r=causes[mode]??={}
      let gone=false,lastRef=null
      const path=obs.map((s,index)=>{
        const v=t.step(s)
        const reason=explain(t,v)
        if(reason==='empty'&&!gone){
          gone=true
          inc(empty,band(index-gate))
          const location=truth[index]
          const kind=!location?'cabin':!lastRef?'startOrLanding':
            location.floor!==lastRef.floor?'level':
            Math.abs(location.point[1]-lastRef.point[1])>.005?'slope':'flat'
          inc(context,kind)
        }
        if(v.event?.kind==='gate'&&index<gate){
          const p=truth[index],link=events.find(e=>e.kind==='gate')
          early.push({station:map.station,mode,seconds:(gate-index)/2,
            sameEntry:v.event.bankIndex===link.bankIndex,paidTruth:p?.paid??null,
            errorBand:p?Math.ceil(Math.hypot(p.point[0]-v.point[0],p.point[2]-v.point[2])):null,
            replayedEarlier:t.stats.restarts>0})
        }
        lastRef=truth[index]
        if(truth[index]){
          inc(r,reason)
          if(v.pending)inc(distress,band(index-gate))
        }
        if(index+1===obs.length)inc(end,reason)
        return v
      })
      sum(totals,'joint_'+mode,grade(row,path))
    }
    if(q.stations.visited%20===0)log(q.stations.visited)
    block=[]
  }})
  for(const [k,v] of Object.entries(totals)){
    assert.deepEqual(v,ref.totals[k])
    const mode=k.split('_')[1],r=causes[mode]
    assert.equal(Object.values(r).reduce((a,b)=>a+b),v.points)
    assert.equal(r.visible,v.points-v.missed)
  }
  assert.equal(i,ref.n)
  return {synthetic:true,fieldVerified:false,walks:i,causes,end,early,empty,distress,context}
}
if(process.argv.includes('--diagnose')){
  const d=await diagnose(console.log)
  writeFileSync(new URL('diagnosis.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
  console.log(d)
}
