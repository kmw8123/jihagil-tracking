import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {score} from '../surface_set/run.mjs'
import {grade,read,paired} from '../terrain/measure.mjs'
import {sum,perturb,prior} from '../floor_bank/experiment.mjs'
import {trace,baseline} from '../bearing/measure.mjs'
import {both} from '../short_gap/model.mjs'
import {continuous} from './model.mjs'

const variants={joint:baseline,hold:both,continuous,raw:x=>continuous(x,true)}
export function vertical(row,out){
  const truth=row.events.filter(e=>e.kind!=='gate')
  const found=out.flatMap((q,i)=>q.event&&q.event.kind!=='gate'?[{l:q.event,i}]:[])
  const count=found.filter(({l,i},j)=>truth[j]?.link.directionId===l.directionId&&i>=truth[j].sample).length
  return {vertical:truth.length,calls:found.length,correct:count,
    early:found.filter(({i},j)=>truth[j]&&i<truth[j].sample).length,
    complete:+(count===truth.length&&found.length===count)}
}

export async function run(log=()=>{}){
  const ctrl=read('../core_surface/result.json')
  const totals={},byMap={},changes={}
  let seed=6101,n=0,checks=0
  const sessions=await visitCore(row=>{
    const {grid,map,probe,origin,observations,mode}=row
    const input={grid,map,probe,origin,prior}
    const key=map.key+'_'+mode
    const detail=byMap[key]={}
    for(const [cond,obs] of [['clean',observations],['drift',perturb(observations,seed++)]]){
      let first
      for(const [name,make] of Object.entries(variants)){
        const k=cond+'_'+name
        let empty=null
        const observed=x=>{
          const t=make(x)
          return {get t(){return t.t},step(s){
            const r=t.step(s)
            if(!t.t.beam.length)empty??=s.ms/500
            return r
          }}
        }
        const {path,dead}=trace(input,obs,observed)
        const half=Math.floor(path.length/2)
        assert.deepEqual(trace(input,obs.slice(0,half),make).path,path.slice(0,half))
        checks++
        const {vertical:v,calls,correct,early,complete}=vertical(row,path)
        const g=grade(row,path)
        if(!first){
          first=path
          const rec={}
          score(rec,row,path)
          if(empty!=null){
            rec.emptyAtSec=empty/2
            rec.emptyContext=!row.truth[empty]?'inTransition':!row.truth[empty-1]?'landing':
              empty<row.events.find(e=>e.kind==='gate').sample?'beforeGate':'afterGate'
          }
          if(rec.ticks.noCabinReference){
            rec.ticks.noVerticalReference=rec.ticks.noCabinReference
            delete rec.ticks.noCabinReference
          }
          assert.deepEqual({...rec,vertical:v,calls,correct},ctrl.scores[map.key][mode][cond])
        }else sum(changes,k,paired(row.truth,first,path))
        const detailRow={points:path.length,hit5:g.hit5,hit3:g.hit3,missed:g.missed,
          horizontal:g.wrongXY,floor:g.wrongFloor,both:g.both,absent:g.noCabinReference,
          gate:g.gate,gateEarly:g.gateEarly,end5:g.end5,dead,
          all:+(g.gateEnd&&complete),vertical:v,calls,correct,early}
        detail[k]=detailRow
        sum(totals,k,detailRow)
      }
    }
    log(key)
    n++
  })
  assert.deepEqual(sessions,ctrl.sessions)
  return {synthetic:true,fieldVerified:false,n,checks,seedStart:6101,totals,byMap,changes}
}
if(process.argv.includes('--core')){
  const r=await run(console.log)
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  for(const [k,v] of Object.entries(r.totals))console.log(k,v.points,v.hit5,v.dead,v.gate,v.correct,v.all)
}
