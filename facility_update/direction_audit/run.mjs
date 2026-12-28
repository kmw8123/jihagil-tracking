import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {turn} from '../corridor_turn/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {grade,paired} from '../terrain/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {individual} from '../stair_pair/measure.mjs'
import {checkMotion} from '../stair_recovery/measure.mjs'
import {distance} from '../surface.mjs'
export const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export const sum=(obj,values)=>{for(const [k,v] of Object.entries(values)){
  assert.ok(Number.isFinite(v),k)
  obj[k]=(obj[k]??0)+v
}}
const registry=read('../parallel_motion/inventory.json')
const alg={before:withStairs,after:turn}
const correct=(p,r)=>!!r&&!p.pending&&p.floor===r.floor&&distance(p.point,r.point)<=5
export function count(path,row,lost,devices,ids){
  const g=grade(row,path),v=vertical(row,path)
  const verticalEvents=row.events.filter(e=>e.kind!=='gate')
  const emitted=path.flatMap((p,i)=>p.event&&p.event.kind!=='gate'?[{at:i,dir:p.event.directionId}]:[])
  const matched=new Set()
  const totals={rides:0,priorLoss:0,onTime:0,atLanding:0,afterTwo:0,afterFive:0,unseen:0}
  for(const e of verticalEvents){
    const {code,first,way}=ids.get(e.link.directionId)
    let start=e.sample-1
    while(start>0&&!row.truth[start])--start
    const k=emitted.findIndex(({at,dir},i)=>!matched.has(i)&&dir===e.link.directionId&&at>=e.sample&&at<=e.sample+10)
    if(k>=0)matched.add(k)
    const hit=dt=>+(e.sample+dt<path.length&&correct(path[e.sample+dt],row.truth[e.sample+dt]))
    const n={rides:1,priorLoss:+(lost>=0&&lost<=start),onTime:+(k>=0),atLanding:hit(0),
      afterTwo:hit(4),afterFive:hit(10),unseen:+(first>=16)}
    const slot=devices[code]??={first,way,total:{}}
    sum(slot.total,n)
    sum(totals,n)
  }
  let run=0,dropped=0,recovered=0,active=false,streak=0,open=0
  for(const [i,r] of row.truth.entries()){
    if(!r){run=0;streak=0;continue}
    if(correct(path[i],r)){
      run=0
      if(++streak>=2&&active){active=false;recovered++}
    }else{
      streak=0
      if(++run>=4&&!active){active=true;dropped++}
    }
  }
  open=+active
  const k=individual(row.events,path)
  return {runs:1,points:path.length,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,
    wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,gate:g.gate,gateEarly:g.gateEarly,gateWrong:g.gateWrong,
    end5:g.end5,dead:+(lost>=0),...v,...k,all:+(g.gateEnd&&v.complete),jumps:checkMotion(path).over1_5,
    ...totals,dropped,recovered,open}
}
export function pins(){
  const paths=['PLAN.md','run.mjs','../parallel_motion/inventory.json','../core_surface/dataset.mjs',
    '../corridor_graph/map.mjs','../corridor_graph/model.mjs','../approach_graph/measure.mjs','../approach_graph/offset.mjs',
    '../corridor_turn/model.mjs','../floor_bank/experiment.mjs','../calibration.json','../terrain/measure.mjs']
  return Object.fromEntries(paths.map(k=>[k,createHash('sha256').update(readFileSync(new URL(k,import.meta.url))).digest('hex')]))
}
export async function part(i){
  const seen={},lookup={},groups={}
  const source=pins()
  let index=0
  const sessions=await visitCore(row=>{
    const {map,mode,origin,observations,graph}=row
    const key=map.key+'_'+mode
    const set=seen[key]??=new Set()
    const token=JSON.stringify([origin,observations])
    if(set.has(token))return
    const seq=set.size
    set.add(token)
    const ids=lookup[key]??=new Map()
    for(const e of row.events){
      if(!e.link)continue
      if(!ids.has(e.link.directionId))ids.set(e.link.directionId,{code:'v'+ids.size,first:seq,
        way:e.link.to.point[1]>e.link.from.point[1]?'up':'down'})
    }
    if(index++%6!==i)return
    const seed=193101+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const side=parallel(row,seq%2?-1:1)
    const group=groups[key]??={routes:0,changed:0,held:0,blocks:0}
    group.routes++
    group.changed+=+(side.changed>0)
    group.held+=side.held
    group.blocks+=side.blocks
    for(const [kind,r] of Object.entries({centre:row,side})){
      const section=group[kind]??={before:{total:{},devices:{}},after:{total:{},devices:{}},diff:{}}
      const controls=[]
      const input={graph,origin,prior}
      const samples=perturb(r.observations,seed)
      for(const [name,create] of Object.entries(alg)){
        const {path,firstLost}=stream(input,samples,create)
        const m=count(path,r,firstLost,section[name].devices,ids)
        assert.equal(m.onTime,m.correct5s)
        assert.equal(m.dropped,m.recovered+m.open)
        assert.equal(m.points,m.hit5+m.missed+m.absent+m.wrongXY+m.wrongFloor+m.both)
        sum(section[name].total,m)
        controls.push(path)
      }
      const {gained,lost}=paired(r.truth,...controls)
      sum(section.diff,{gained,lost,better:+(gained>lost),worse:+(gained<lost),tie:+(gained===lost)})
    }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  for(const [k,set] of Object.entries(seen)){
    assert.equal(set.size,registry.reports[k].all.routes)
    assert.equal(lookup[k].size,registry.reports[k].all.directions)
  }
  assert.equal(index,281)
  assert.deepEqual(sessions,registry.summary)
  assert.deepEqual(source,pins())
  return {part:i,synthetic:true,fieldVerified:false,groups,source}
}
const arg=process.argv.find(v=>v.startsWith('--shard='))
if(arg){
  const i=Number(arg.slice(8))
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  const result=await part(i)
  writeFileSync(new URL('batch'+i+'.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log(i,Object.values(result.groups).reduce((s,v)=>s+v.routes,0))
}
