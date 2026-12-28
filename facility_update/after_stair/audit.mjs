import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {finish} from '../core_landing/model.mjs'
import {memory} from '../stair_memory/model.mjs'
import {individual} from '../stair_pair/measure.mjs'
import {distance,dot,vector,turn} from '../surface.mjs'

const rd=x=>Number.isFinite(x)?Math.round(x*100)/100:null
export function classify(row,i,before){
  const gate=row.events.find(e=>e.kind==='gate')
  const rel=i-gate.sample
  for(const [j,e] of row.events.filter(e=>e.kind==='stairs').entries()){
    let start=e.sample
    while(start>0&&!row.truth[start-1])start--
    if(start<=i&&i<=e.sample+3)
      return {stage:before?.flight?'onStair':i<e.sample?'missedStair':'landing',stair:j+1,rel}
  }
  return {stage:Math.abs(rel)<=3?'gateZone':rel<0?'flatBeforeGate':'flatAfterGate',stair:0,rel}
}

export function audit(row,obs){
  const {map,grid,probe,origin}=row
  const t=memory({map,grid,probe,origin,prior}),log=[],path=[]
  let i=-1
  for(const [j,o] of obs.entries()){
    log.push(t.t.beam.map(p=>({floor:p.level,point:p.w.point,paid:p.w.paid>=0,hold:!!p.hold,
      flight:grid.progress(p.w.i)!=null,gate:!!p.gate,drag:p.drag??0})))
    path.push(t.step({ms:o.ms,pressure:o.pressure,delta:o.delta.slice()}))
    if(i<0&&!t.t.beam.length)i=j
  }
  const g=grade(row,path),start=log[i]?.[0]
  const gate=row.events.find(e=>e.kind==='gate')
  const hits=path.filter(x=>x.event?.kind==='gate')
  const keys=['hit3','hit5','missed','gate','gateEarly','end5']
  const out={...Object.fromEntries(keys.map(k=>[k,g[k]])),...individual(row.events,path),cut:i,points:path.length,
    rescues:t.interventions.length,stage:'survived',sent:hits.length,afterLost:i>=0?path.length-i:0}
  if(i<0)return out
  const e=map.links.find(l=>l.kind==='gate'&&!l.from.paid&&l.bankIndex===gate.bankIndex&&l.from.floor===start.floor)
  const pre=log[gate.sample]?.[0]
  const j=path.findLastIndex((q,k)=>!q.pending&&k<i&&row.truth[k])
  const r=j>=0?row.truth[j]:null
  const last=r?distance(r.point,path[j].point):null
  const vec=e?vector(e.center,start.point):null
  const a=e?.from.axis
  const u=row.events.find(e=>e.kind==='stairs'&&e.sample>=i)?.link.from
  const d=u&&u.floor===start.floor&&u.paid===start.paid?Math.min(...log[i].map(p=>distance(p.point,u.point))):null
  return {...out,...classify(row,i,start),paidAtLoss:start.paid,priorGatePending:start.gate,
    lastError:rd(last),lastShownCorrect:r?path[j].floor===r.floor&&last<=5:false,
    stepsSinceVisible:i-j,gateDistance:rd(e?distance(start.point,e.center):null),
    normal:rd(a?dot(vec,a):null),across:rd(a?Math.abs(turn(vec,a)):null),
    gateAtTruth:rd(pre?distance(pre.point,row.truth[gate.sample].point):null),
    stairGap:rd(d),bankAccepted:hits.length===1&&hits[0].event.bankIndex===gate.bankIndex,
    held:start.hold,contact:rd(start.drag)}
}

export async function replay(fresh){
  const ref=read('../stair_memory/'+(fresh?'fresh':'summary')+'.json').sets
  const sets={},ix={}
  await visitCore(row=>{
    const site=row.map.key,j=ix[site]??0
    ix[site]=j+1
    for(const {seq,seed,recovered} of ref[site].filter(e=>e.seq===j)){
      const r=audit(row,perturb(row.observations,seed))
      for(const key of ['points','hit3','hit5','missed','gate','gateEarly','rescues','correct5s','unmatched','end5'])
        assert.equal(r[key],recovered[key],key)
      ;(sets[site]??=[]).push({...r,seq,seed})
      console.log(seed,r.stage,r.cut,r.rel,r.paidAtLoss,r.lastError,r.across,r.stairGap)
    }
  },{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site!=='gangnam'&&kind==='stairs'})
  const all=Object.values(sets).flat()
  assert.equal(all.length,16)
  return {synthetic:true,fieldVerified:false,posthoc:true,sets}
}
if(process.argv.includes('--audit-gates')){
  const fresh=process.argv.includes('--second')
  const d=await replay(fresh)
  writeFileSync(new URL(fresh?'second.json':'first.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
}
