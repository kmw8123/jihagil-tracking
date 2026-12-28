import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {performance} from 'node:perf_hooks'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {sample,stopBefore} from '../next_paths/measure.mjs'
import {read,grade,paired} from '../terrain/measure.mjs'
import {perturb,prior,sum,timing} from '../floor_bank/experiment.mjs'
import {contact} from '../contact/model.mjs'
import {Retrace} from '../retrace/model.mjs'
import {tracker} from './model.mjs'

export const baseline=input=>new Retrace(input,contact)
export function other(block){
  const key=r=>JSON.stringify([r.origin,r.observations])
  const seen=new Set(sample(block).map(key))
  const rows=[]
  const group=['normal','elevator'].map(m=>block.filter(x=>x.mode===m)).filter(a=>a.length)
  for(const a of group)seen.add(key(a[0]))
  for(const a of group){
    const next=a.find(x=>!seen.has(key(x)))
    if(next){seen.add(key(next));rows.push(next)}
  }
  return rows
}

export function trace(input,observations,make,times){
  const t=make(input)
  let dead=0
  const path=observations.map(({ms,delta,pressure})=>{
    const start=performance.now()
    const r=t.step({ms,delta:delta.slice(),pressure})
    if(times)times.push(performance.now()-start)
    if(!t.t.beam.length)dead=1
    return r
  })
  return {path,dead}
}
export function negative(path){
  const wrongGate=path.some(p=>p.event?.kind==='gate')
  const paid=path.some(p=>!p.pending&&p.paid)
  const last=path.at(-1)
  return {cases:1,wrongGate:+wrongGate,paid:+paid,error:+(wrongGate||paid),pending:+!!last.pending,
    clearEnd:+(!last.pending&&!paid&&!wrongGate)}
}

export async function compare({methods,select=sample,seed=4001,modify=perturb,log=()=>{},perMode=5,allStops=true}){
  const ref=read('../next_paths/summary.json')
  const totals={},comparison={},stop={},empty={},early={},costs={},time={}
  let n=0,checks=0,block=[],stations=0
  const fixed=seed===4001&&select===sample&&modify===perturb
  assert.equal(Object.keys(methods)[0],'joint')
  const a=await visitSet(root,row=>{block.push(row)},{perMode,progress:q=>{
    const rows=select(block)
    stations+=+!!rows.length
    for(const row of rows){
      const {grid,map,probe,origin,mode}=row
      const observations=modify(row.observations,seed+n)
      const input={grid,map,probe,origin,prior}
      const at=row.events.find(e=>e.kind==='gate').sample
      let left,first
      for(const [name,make] of Object.entries(methods)){
        const {path,dead}=trace(input,observations,make,costs[name]??=[])
        const stats=grade(row,path)
        const key=name+'_'+mode
        if(allStops||n%10===0){
          const cut=trace(input,stopBefore(observations,at),make).path
          assert.deepEqual(cut.slice(0,at),path.slice(0,at))
          sum(stop,key,negative(cut));checks++
        }
        sum(totals,key,stats)
        sum(empty,key,{dead})
        if(stats.gateEarly)(early[key]??=[]).push(map.station)
        if(!left){first=path;left=stats;continue}
        const d=paired(row.truth,first,path)
        assert.equal(stats.hit5-left.hit5,d.gained-d.lost)
        sum(comparison,key,{...d,improved:+(stats.hit5>left.hit5),worse:+(stats.hit5<left.hit5)})
      }
      n++
    }
    if(q.stations.visited%20===0)log([q.stations.visited,n])
    block=[]
  }})
  assert.equal(a.stations.visited,99)
  if(fixed){
    assert.equal(n,ref.n)
    for(const k of ['joint_normal','joint_elevator']){
      assert.deepEqual(totals[k],ref.totals[k])
      if(allStops)assert.deepEqual(stop[k],ref.stop[k])
    }
  }
  for(const [name,v] of Object.entries(costs))time[name]=timing(v)
  return {synthetic:true,fieldVerified:false,seed,n,stations,checks,totals,comparison,stop,empty,early,time}
}
export function save(target,r){
  writeFileSync(target,JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  for(const [k,t] of Object.entries(r.totals))console.log(k,t.hit3,t.hit5,t.missed,t.wrongXY,t.wrongFloor,t.gateEarly,t.fullEnd,r.empty[k].dead)
}
if(process.argv.includes('--bearing')){
  const r=await compare({methods:{joint:baseline,bearing:tracker},log:console.log})
  save(new URL('summary.json',import.meta.url),r)
}
