import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk} from '../route_evidence/stream.mjs'
import {materials} from '../floor_labels/source.mjs'
import {bank} from '../floor_bank/bank.mjs'
import {perturb,split,grade,sum,prior} from '../floor_bank/experiment.mjs'
import {thirds} from '../subcell/measure.mjs'
import {distance} from '../surface.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))

export function gap(candidate,ref){
  const w=candidate.w
  if((w.paid>=0)!==(ref.paid>=0)||Math.abs(w.point[1]-ref.point[1])>.30)return Infinity
  return distance(w.point,ref.point)
}
function near(candidates,ref){
  let min=Infinity
  for(const c of candidates)min=Math.min(min,gap(c,ref))
  return min
}
function inspect(Type,t,s){
  const child=[]
  const rejected=new Set()
  let cause=null
  class Monitor extends Type{
    extend(p,v,h,next){
      const code=super.extend(p,v,h,q=>{child.push(q);next(q)})
      if(code)rejected.add(code)
    }
  }
  const model=new Monitor(t.map,s.origin,prior,t.probe)
  const out=[],detail=[]
  for(const [i,{ms,delta,pressure}] of s.observations.entries()){
    child.length=0;rejected.clear()
    const z=model.step({ms,delta:delta.slice(),pressure})
    out.push(z)
    if(!model.legacy&&!model.beam.length&&cause===null)cause=[...rejected].sort().join('+')||'noMoves'
    if(s.reference[i]===null||model.legacy)continue
    const ref=t.walk[s.reference[i]]
    const idx=s.reference[i]
    const pass=!z.pending && z.floor===t.grid.floor(ref.i)&&distance(z.point,ref.point)<=5
    detail.push({created:near(child,ref),kept:near(model.beam,ref),alive:model.beam.length>0,
      pending:z.pending,pass,after:idx>=t.gate})
  }
  const scored=grade(t,s,out)
  return {scored,detail,cause}
}
export function review(rows,r,pass){
  const i=rows.findIndex(z=>z.kept>r)
  const reason=i<0?'retained':rows[i].created<=r?'removed':!rows[i].alive?'empty':'outside'
  return {cases:1,retained:0,empty:0,outside:0,removed:0,[reason]:1,
      beforeGate:+(i>=0&&!rows[i].after),back:+(i>=0&&rows.slice(i+1).some(z=>z.kept<=r)),
      passAfterLoss:+(i>=0&&pass),failedDespiteRetention:+(i<0&&!pass),
      ticks:rows.length,nearby:rows.filter(z=>z.kept<=r).length,display:rows.filter(z=>z.pass).length,
      pendingNearby:rows.filter(z=>z.kept<=r&&z.pending).length,
      wrongNearby:rows.filter(z=>z.kept<=r&&!z.pending&&!z.pass).length}
}
export async function measure(){
  const grades={},details={},byStation={},causes={}
  const control=read('../subcell/rescue.json')
  await audit(root,t=>{
    const T=bank(t.grid,materials(root,t.grid,t.map))
    const s=adaptWalk(t)
    const trial=(name,portion)=>{
      const {scored,detail,cause}=inspect(T,t,portion)
      sum(grades,name,scored)
      if(!detail.length)return
      if(cause)sum(causes,name,{[cause]:1})
      for(const r of [1,5]){
        const k=name+'_'+r
        const v=review(detail,r,scored.pass)
        sum(details,k,v)
        sum(byStation[t.map.station]??={},k,v)
      }
    }
    trial('clean',s);trial('split',split(s));trial('third',thirds(s))
    for(let i=17;i<=32;i++)trial(i<=24?'fresh':'new',{...s,observations:perturb(s.observations,i)})
  })
  for(const [k,v] of Object.entries(grades))assert.deepEqual(v,control.totals[k+'_original'])
  return {development:true,measured:false,grades,details,byStation,causes}
}
if(process.argv.includes('--rejection-review')){
  const {causes,...d}=await measure()
  assert.deepEqual(d,read('./summary.json'))
  writeFileSync(new URL('causes.json',import.meta.url),JSON.stringify(causes,null,2)+'\n',{flag:'wx'})
  console.log(causes)
}
if(process.argv.includes('--beam-review')){
  const {causes,...doc}=await measure()
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(doc,null,2)+'\n',{flag:'wx'})
  for(const [k,v] of Object.entries(doc.details))console.log(k,v.cases,v.retained,v.empty,v.outside,v.removed,v.beforeGate,v.back,v.failedDespiteRetention,v.nearby,v.pendingNearby,v.wrongNearby)
}
