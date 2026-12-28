import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {finish} from '../core_landing/model.mjs'
import {projected} from './model.mjs'
import {distance} from '../surface.mjs'

export function inspect(row,obs){
  const {map,grid,probe,origin}=row
  const t=projected({map,grid,probe,origin,prior})
  const log=[],path=[]
  let cut=-1
  for(const [i,o] of obs.entries()){
    const known=t.t.beam.map(q=>({level:q.level,foot:q.w.point,stair:grid.progress(q.w.i),
      paid:q.w.paid>=0,fare:!!q.gate,held:!!q.hold,ride:!!q.ride}))
    log.push(known)
    path.push(t.step({...o,delta:o.delta.slice()}))
    if(!t.t.beam.length&&cut<0)cut=i
  }
  const g=grade(row,path)
  const out={hit5:g.hit5,empty:cut}
  if(cut<0){out.stage='survived';return out}
  const current=log[cut],best=current[0]
  out.stage=best?.stair!=null?'onFlight':!row.truth[cut]?'verticalMissed':
    row.events.some(e=>e.kind==='stairs'&&e.sample===cut)?'landing':
      row.events.some(e=>e.kind==='gate'&&Math.abs(e.sample-cut)<=3)?'gateArea':'flat'
  const stairs=row.events.filter(e=>e.kind==='stairs')
  const begin=stairs.map(e=>{
    let b=e.sample-1
    while(!row.truth[b])b--
    return b+1
  })
  out.beforeFirst=cut<begin[0]
  out.entrances=[]
  for(const [j,e] of stairs.entries()){
    if(begin[j]>cut)continue
    const prev=log[begin[j]]
    const eligible=prev.filter(q=>q.level===e.link.from.floor&&q.paid===e.link.from.paid)
    const errors=eligible.map(q=>distance(q.foot,e.link.from.point))
    const gap=errors.length?Math.min(...errors):null
    let clear=false
    for(const q of eligible){
      const result=probe({point:q.foot,floor:q.level,paid:q.paid},[e.link.from.point])
      if(result&&result.crossings===0&&distance(result.point,e.link.from.point)<.03)clear=true
    }
    out.entrances.push({noEligible:!eligible.length,
      within12cm:gap!=null&&gap<=.12,within5m:gap!=null&&gap<=5,
      minGap:gap==null?null:Math.round(gap*100)/100,clear})
  }
  return out
}

export async function run(){
  const ref=read('../stair_pair/additional.json').sets
  const sets={ddp:[],wangsimni:[]},seen=new Map()
  await visitCore(row=>{
    const {map,origin,observations}=row
    const prev=seen.get(map.key)??new Set()
    const hash=JSON.stringify([origin,observations])
    if(prev.has(hash)||prev.size>=4)return
    const seq=prev.size
    prev.add(hash)
    seen.set(map.key,prev)
    for(const entry of ref[map.key].filter(x=>x.seq===seq)){
      const r=inspect(row,perturb(observations,entry.seed))
      assert.equal(r.hit5,entry.projected.hit5)
      sets[map.key].push(r)
      console.log(map.key,entry.seed,r.stage,r.empty,r.entrances.map(q=>[q.minGap,q.clear]))
    }
  },{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site!=='gangnam'&&kind==='stairs'})
  return {synthetic:true,fieldVerified:false,posthoc:true,sets}
}
if(process.argv.includes('--diagnose')){
  const d=await run()
  writeFileSync(new URL('diagnosis.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
}
