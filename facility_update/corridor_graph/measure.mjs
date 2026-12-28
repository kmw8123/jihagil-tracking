import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {performance} from 'node:perf_hooks'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {individual,returnCase,returnGrade} from '../stair_pair/measure.mjs'
import {checkMotion} from '../stair_recovery/measure.mjs'
import {compile,fullMap} from './map.mjs'
import {stream} from './model.mjs'

export function record(row,obs,make,negative,seed){
  const {origin,graph}=row
  const input={origin,graph,prior}
  const {path,firstLost}=stream(input,obs,make)
  const g=grade(row,path),v=vertical(row,path)
  const q={points:path.length,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,
    wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,
    gate:g.gate,gateEarly:g.gateEarly,gateWrong:g.gateWrong,end5:g.end5,dead:+(firstLost>=0),
    ...v,...individual(row.events,path),all:+(g.gateEnd&&v.complete),motion:checkMotion(path)}
  if(negative){
    const obs2=seed?perturb(negative.data,seed):negative.data
    const back=stream(input,obs2,make)
    const n=negative.j+1+Math.floor((row.events.find(e=>e.kind==='stairs').sample-negative.j)/2)
    assert.deepEqual(path.slice(0,n),back.path.slice(0,n))
    q.turn={...returnGrade(negative,back.path),dead:+(back.firstLost>=0)}
  }else{
    const n=Math.floor(path.length/2)
    assert.deepEqual(path.slice(0,n),stream(input,obs.slice(0,n),make).path)
  }
  return {q,path,firstLost}
}
export async function run(make,log=()=>{},options={}){
  const {offset=0,limit=4,selected=['stairs','elevator'],prefix=0}=options
  const stats={},reports=[],seen={},initial=performance.now()
  const refs=['summary','fresh'].map(s=>read('../stair_memory/'+s+'.json').sets)
  await visitCore(row=>{
    const {graph,map,mode,observations,origin}=row
    const key=map.key+'_'+mode
    const hist=seen[key]??=new Set()
    const hash=JSON.stringify([origin,observations])
    if(hist.has(hash))return
    const seq=hist.size
    hist.add(hash)
    if(seq<offset||seq>=offset+limit)return
    stats[map.key]=graph.stats
    const neg=mode==='stairs'?returnCase(row):null
    const previous=mode==='stairs'&&offset===0&&seq<4&&!prefix
    const list=previous?refs.flatMap(d=>d[map.key].filter(r=>r.seq===seq)):
      [0,1,2,3].map(i=>({seed:(prefix||30001)+seq*4+i+(map.key==='ddp'?0:1000)+(mode==='stairs'?0:500)}))
    const outputs=[]
    for(const {seed,recovered} of [{seed:0},...list]){
      const obs=seed?perturb(observations,seed):observations
      const {q,firstLost}=record(row,obs,make,neg,seed)
      if(recovered)assert.equal(recovered.points,q.points)
      reports.push({key,seq,seed,q,firstLost})
      outputs.push([q.hit5,q.all,firstLost])
    }
    log(key,seq,observations.length,outputs)
  },{limit:limit+offset,compileStation:options.compileStation??compile,allow:(k,m)=>k!=='gangnam'&&selected.includes(m)})
  log('elapsed sec',(performance.now()-initial)/1000)
  return {synthetic:true,fieldVerified:false,stats,reports}
}
if(process.argv.includes('--long-spans')){
  const r=await run(undefined,console.log,{compileStation:fullMap})
  writeFileSync(new URL('length.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
}
if(process.argv.includes('--corridors')){
  const result=await run(undefined,console.log)
  writeFileSync(new URL('report.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
}
