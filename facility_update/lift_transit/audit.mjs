import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {turn} from '../corridor_turn/model.mjs'
import {read,sum,pins} from '../direction_audit/run.mjs'
import {animation} from '../turn_reference/reference.mjs'
import {root} from '../surface_set/run.mjs'
import {grade} from '../terrain/measure.mjs'
import {timeline,score} from '../vertical_timeline/audit.mjs'
import {riding} from './model.mjs'

export function hold(t,obs,change){
  const fork=Object.assign(Object.create(Object.getPrototypeOf(t)),t,{beam:t.beam.map(p=>({...p,
    queue:p.queue.slice()})),h:t.h.slice()})
  let count=0,events=0
  for(const [i,h] of change.entries()){
    const x={ms:obs.ms+500*(i+1),delta:[0,0],pressure:obs.pressure*Math.exp(-h/8434.5)}
    const q=fork.step(x)
    if(q.pending&&riding(fork,x))count++
    if(q.event?.kind==='elevator')events++
  }
  return {attempts:1,active:+!!t.beam.length,falseState:+!!count,wrongArrival:+!!events}
}
export function controls(t,x,result){
  for(const name of ['still','pulse','rise','fall']){
    const heights=Array.from({length:16},(_,i)=>{
      if(name==='still')return 0
      if(name==='pulse')return i===2?1:0
      return (name==='rise'?1:-1)*Math.min(1.2,.15*(i+1))
    })
    sum(result[name]??={},hold(t,x,heights))
  }
}
function run(input,samples,forks,checks){
  const f=turn(input),path=[],states=[]
  for(const [i,x] of samples.entries()){
    const r=f.step(x)
    path.push(r)
    states.push(r.pending?riding(f,x):null)
    if(forks.has(i))controls(f,x,checks)
  }
  return {path,states}
}
export async function collect(i){
  const src=read('batch'+i+'.json')
  assert.deepEqual(src.source,pins())
  const sites=await animation(root)
  const seen={},results={}
  let seqAll=0
  await visitCore(row=>{
    const {origin,mode,observations,map,graph}=row
    const key=map.key+'_'+mode
    const token=JSON.stringify([origin,observations]),lst=seen[key]??=new Set()
    const seq=lst.size
    lst.add(token)
    if(lst.size===seq||seqAll++%6!==i)return
    const d=results[key]??={centre:{checks:{}},side:{checks:{}}}
    const seed=193101+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const forks=new Set()
    for(const e of row.events)if(e.kind==='elevator'){
      let start=e.sample-1
      while(!row.truth[start])start--
      forks.add(start)
    }
    const traces={}
    for(const [k,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const out=run({origin,graph,prior},perturb(r.observations,seed),forks,d[k].checks)
      const g=grade(r,out.path)
      sum(d[k],{runs:1,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,points:out.path.length})
      traces[k]=out
    }
    const {list}=timeline(row,sites[map.key])
    const table=new Map(list.map(t=>[t.i,t]))
    for(const [k,{states}] of Object.entries(traces)){
      const perTrip=new Set(),shown=new Set()
      let priorIdx=-2,first=-1,correct=0,invalid=0,away=0,issued=0,incorrectDirection=0
      for(const [tick,state] of states.entries()){
        const ref=table.get(tick)
        if(ref&&tick!==priorIdx+1)first=tick
        if(ref)priorIdx=tick
        if(!state)continue
        assert.equal(state.floor,null)
        assert.equal(state.event,null)
        issued++
        if(!ref||mode!=='elevator'){away++;continue}
        const s=score(state,null,ref)
        shown.add(first)
        if(s.displayedJoint){correct++;perTrip.add(first)}
        else{invalid++;incorrectDirection+=+(state.flight.direction!==ref.id)}
      }
      sum(d[k],{issued,correct,invalid,incorrectDirection,away,walksWithFalse:+!!away,
        rides:forks.size,tripsShown:shown.size,tripsCorrect:perTrip.size})
    }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(seqAll,281)
  for(const [k,conditions] of Object.entries(results))for(const [kind,count] of Object.entries(conditions)){
    const ref=src.groups[k][kind].after.total
    for(const key of ['runs','hit3','hit5','missed','absent','points'])assert.equal(count[key],ref[key])
    assert.equal(count.issued,count.correct+count.invalid+count.away)
    if(k.endsWith('elevator'))assert.equal(count.rides,ref.rides)
  }
  return {results,synthetic:true,fieldVerified:false,part:i}
}
const arg=process.argv.find(v=>v.startsWith('--ride='))
if(arg){
  const n=Number(arg.slice(7))
  assert.ok(Number.isInteger(n)&&n>=0&&n<6)
  const result=await collect(n)
  writeFileSync(new URL('check'+n+'.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log(n,'matched')
}
