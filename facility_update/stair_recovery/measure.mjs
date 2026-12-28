import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {grade,paired} from '../terrain/measure.mjs'
import {trace} from '../bearing/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {finish} from '../core_landing/model.mjs'
import {recovered} from './model.mjs'
import {read} from '../terrain/measure.mjs'
import {reach} from '../stair_pair/additional.mjs'
import {projected} from '../stair_pair/model.mjs'
import {individual,returnCase,returnGrade} from '../stair_pair/measure.mjs'
import {distance} from '../surface.mjs'

export function checkMotion(path){
  let peak=0,count=0
  for(let i=1;i<path.length;i++){
    const a=path[i-1],b=path[i]
    if(a.pending||b.pending||a.floor!==b.floor)continue
    const gap=distance(a.point,b.point)
    if(gap>1.5)count++
    peak=Math.max(peak,gap)
  }
  return {over1_5:count,peak:Math.round(peak*100)/100}
}

export async function replay(log=()=>{},fresh=false,variant=recovered){
  const ref=read('../stair_pair/additional.json').sets
  const sets={},seen=new Map()
  for(const k of ['ddp','wangsimni'])sets[k]=[]
  await visitCore(row=>{
    const {map,grid,probe,origin,mode,observations}=row
    if(mode!=='stairs')return
    const input={map,grid,probe,origin,prior}
    const prev=seen.get(map.key)??new Set()
    const hash=JSON.stringify([origin,observations])
    if(prev.has(hash)||prev.size>=4)return
    const seq=prev.size
    prev.add(hash)
    seen.set(map.key,prev)
    const turn=returnCase(row)
    for(let k=0;k<2;k++){
      const seed=(fresh?20101:19101)+(map.key==='ddp'?0:8)+2*seq+k
      const info={seed,seq,repeat:seq===0}
      const noisy=perturb(observations,seed)
      let original
      for(const [name,make] of Object.entries({projected,recovered:variant})){
        let live
        const {path,dead}=trace(input,noisy,x=>live=make(x))
        const g=grade(row,path),v=vertical(row,path)
        const result=info[name]={points:path.length,hit5:g.hit5,hit3:g.hit3,missed:g.missed,
          absent:g.noCabinReference,wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,
          gate:g.gate,gateEarly:g.gateEarly,end5:g.end5,dead,...v,...individual(row.events,path),
          all:+(g.gateEnd&&v.complete),...reach(row,path)}
        if(!original){
          original=path
          if(!fresh)assert.equal(g.hit5,ref[map.key].find(q=>q.seed===seed).projected.hit5)
        }
        else {
          const delta=paired(row.truth,original,path)
          assert.equal(delta.gained-delta.lost,g.hit5-info.projected.hit5)
          info.delta=delta
        }
        result.motion=checkMotion(path)
        result.rescues=live.interventions?.length??0
        result.maxCorrection=Math.round(Math.max(0,...(live.interventions??[]))*100)/100
        if(turn){
          const neg=trace(input,perturb(turn.data,seed),make)
          const n=turn.j+1+Math.floor((row.events.find(e=>e.kind==='stairs').sample-turn.j)/2)
          assert.deepEqual(neg.path.slice(0,n),path.slice(0,n))
          result.turn={...returnGrade(turn,neg.path),dead:neg.dead}
        }
      }
      sets[map.key].push(info)
      log(map.key,seed,info.projected.hit5,info.recovered.hit5,info.recovered.rescues,info.recovered.correct,info.recovered.all)
    }
  },{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site!=='gangnam'&&kind==='stairs'})
  return {synthetic:true,fieldVerified:false,fresh,sets}
}
if(process.argv.includes('--restore')||process.argv.includes('--new-stairs')){
  const fresh=process.argv.includes('--new-stairs')
  const results=await replay(console.log,fresh)
  writeFileSync(new URL(fresh?'fresh.json':'summary.json',import.meta.url),JSON.stringify(results,null,2)+'\n',{flag:'wx'})
}
