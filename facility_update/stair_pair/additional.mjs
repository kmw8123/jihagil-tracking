import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {grade,paired} from '../terrain/measure.mjs'
import {trace} from '../bearing/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {finish} from '../core_landing/model.mjs'
import {flat} from '../flat_exit/model.mjs'
import {projected} from './model.mjs'
import {individual,returnCase,returnGrade} from './measure.mjs'
import {distance} from '../surface.mjs'

export function reach(row,path){
  const event=row.events.find(e=>e.kind==='stairs')
  let start=event.sample-1
  while(!row.truth[start])start--
  const point=path[start]
  const satisfied=!point.pending&&point.floor===row.truth[start].floor
  const err=satisfied?distance(point.point,row.truth[start].point):Infinity
  return {approachHit:+(err<=5),approachPending:+point.pending,nearFoot:+(err<=.12),approachWrong:+(err>5&&!point.pending)}
}

export async function replay(log=()=>{}){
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
      const seed=19101+(map.key==='ddp'?0:8)+2*seq+k
      const info={seed,seq,repeat:seq===0}
      const noisy=perturb(observations,seed)
      let original
      for(const [name,make] of Object.entries({flat,projected})){
        const {path,dead}=trace(input,noisy,make)
        const g=grade(row,path),v=vertical(row,path)
        const result=info[name]={points:path.length,hit5:g.hit5,hit3:g.hit3,missed:g.missed,
          absent:g.noCabinReference,wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,
          gate:g.gate,gateEarly:g.gateEarly,end5:g.end5,dead,...v,...individual(row.events,path),
          all:+(g.gateEnd&&v.complete),...reach(row,path)}
        if(!original)original=path
        else {
          const delta=paired(row.truth,original,path)
          assert.equal(delta.gained-delta.lost,g.hit5-info.flat.hit5)
          info.delta=delta
        }
        if(turn){
          const neg=trace(input,perturb(turn.data,seed),make)
          const n=turn.j+1+Math.floor((row.events.find(e=>e.kind==='stairs').sample-turn.j)/2)
          assert.deepEqual(neg.path.slice(0,n),path.slice(0,n))
          result.turn={...returnGrade(turn,neg.path),dead:neg.dead}
        }
      }
      sets[map.key].push(info)
      log(map.key,seed,info.flat.hit5,info.projected.hit5,info.projected.all,info.projected.approachHit)
    }
  },{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site!=='gangnam'&&kind==='stairs'})
  return {synthetic:true,fieldVerified:false,sets}
}
if(process.argv.includes('--pair-seeds')){
  const results=await replay(console.log)
  writeFileSync(new URL('additional.json',import.meta.url),JSON.stringify(results,null,2)+'\n',{flag:'wx'})
}
