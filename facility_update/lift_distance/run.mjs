import assert from 'node:assert/strict'
import {writeFileSync,readFileSync,existsSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {read,sum,pins} from '../direction_audit/run.mjs'
import {measure,get,stamps} from '../lift_history/run.mjs'
import {diagnose} from '../lift_residual/audit.mjs'
import {ridesOf} from '../lift_loss_origin/audit.mjs'
import {norm} from '../surface.mjs'
import {pair,candidate} from './model.mjs'
const hist=(o,k,v)=>{const q=o[k]??={};q[v]=(q[v]??0)+1}

export function replay(input,samples){
  const f=pair(input),c=f.cases[0]
  const states=f.cases.map(a=>({path:[],empty:[],attempts:a.attempts}))
  const stops=new Map(),checks=new Map()
  for(const [i,{ms,delta,pressure}] of samples.entries()){
    const still=norm(delta)<1e-8
    const before=still&&!c.stop&&c.recent.length?{
      beam:c.t.beam,initial:c.t.h.at(-1),heading:c.recent.reduce(([x,y],v)=>[x+v[0],y+v[1]],[0,0]),
      past:c.past.slice()}:null
    if(!still&&f.cases[1].stop)checks.set(i,{...f.context,delta})
    const v=f.step({ms,pressure,delta:delta.slice()})
    if(before&&c.stop)stops.set(i-1,{...before,stop:c.stop})
    for(const [j,s] of states.entries()){
      s.path.push(v[j])
      s.empty.push(!f.cases[j].t.beam.length)
    }
  }
  for(const ms of f.extra)assert.ok(states[1].attempts.some(a=>a.ms===ms))
  return {base:states[0],trial:states[1],stops,checks,extra:new Set(f.extra)}
}
export function controls(graph,x){
  const {anchor,steps,ready,stop,delta}=x
  if(!ready||!anchor||!steps.length||!stop)return {attempts:1,available:0}
  const h0=anchor[0].point[1],profile=stop.heights
  const test=(heights=profile,moves=steps,exit=delta)=>
    +!!candidate(graph,prior,anchor,moves,{...stop,heights},exit)
  const flip=d=>d.map(v=>-v)
  return {attempts:1,available:1,matching:test(),
    flat:test(profile.map(()=>h0)),
    pulse:test(profile.map((v,i)=>i===1?v:h0)),
    reverseHeight:test(profile.map(y=>2*h0-y)),
    reversal:test(profile.concat(profile.slice().reverse(),[h0])),
    noExit:test(profile,steps,[0,0]),
    reverseApproach:test(profile,steps.map(flip)),
    reverseExit:test(profile,steps,flip(delta)),
    partial:test(profile.map((y,i)=>h0+(y>h0?1:-1)*Math.min(i*.15,1.2)))}
}
function timely(path,ride){
  return path.slice(ride.sample,ride.sample+11).some(q=>q.event?.directionId===ride.link.directionId)
}
function detail(out,row,input,samples,ids,score){
  const {base,trial,stops,extra,checks}=out
  const initial=diagnose(row,samples,{extended:base,plain:base,stops},ids)
  const rides=ridesOf(row)
  assert.equal(initial.length,rides.length)
  let newCount=0
  for(const [j,r] of rides.entries()){
    const q=initial[j],ok=timely(trial.path,r),added=extra.has(500*(r.sample+1))
    newCount+=+added
    if(q.kind==='miss'){
      hist(score,'failed',q.stage)
      if(ok)hist(score,'newHits',q.stage)
      if(added)hist(score,'newAttempts',q.stage)
      if(ok&&added)hist(score,'direct',q.stage)
    }else if(!ok)hist(score,'lost',q.stage)
    if(added)hist(score,'directWay',q.way)
    const x=checks.get(r.sample+1)
    sum(score.controls??={},x?controls(input.graph,x):{attempts:1,available:0})
  }
  sum(score.synthetic??={},{extra:extra.size,otherAttempt:extra.size-newCount,
    active:+!!extra.size,newGate:+trial.path.some((q,j)=>q.event?.kind==='gate'&&q.event!==base.path[j].event)})
}

export async function audit(prefix){
  const source=pins(),code=stamps(),expected=get(prefix+'-summary.json')
  for(let i=0;i<6;i++){
    assert.deepEqual(get(prefix+i+'.json').code,code)
    assert.deepEqual(read('batch'+i+'.json').source,source)
  }
  const seen={},lookup={},groups={},totals={},devices={}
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
    for(const e of row.events)if(e.link&&!ids.has(e.link.directionId))
      ids.set(e.link.directionId,{code:'v'+ids.size,first:seq,
        way:e.link.to.point[1]>e.link.from.point[1]?'up':'down'})
    const seed=(prefix==='fresh'?813711:193101)+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const group=groups[key]??={}
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const section=group[kind]??={changes:{}}
      const input={graph,origin,prior},samples=perturb(r.observations,seed)
      const out=replay(input,samples)
      for(const name of ['base','trial']){
        const arm=section[name]??={total:{},devices:{},checks:{}}
        measure(out[name],r,arm,ids,out.base)
      }
      detail(out,r,input,samples,ids,section.changes)
    }
    if(++index%20===0)console.log(prefix,index,'routes')
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(index,281)
  assert.deepEqual(sessions,read('../parallel_motion/inventory.json').summary)
  const failed={}
  for(const [k,b] of Object.entries(groups))for(const [kind,obj] of Object.entries(b)){
    const ref=expected.groups[k][kind].extended
    assert.deepEqual(obj.base.total,ref.t)
    for(const [x,v] of Object.entries(ref.audit))
      if(!['gained','lost'].includes(x))assert.equal(obj.base.checks[x],v)
    for(const name of ['base','trial']){
      const {total:t,checks:c,devices:d}=obj[name]
      assert.equal(t.hit5,obj.base.total.hit5+c.gained-c.lost)
      assert.equal(c.attempts,c.overdue+c.correct+c.wrong)
      const arm=(totals[kind]??={})[name]??={total:{},checks:{}}
      sum(arm.total,t);sum(arm.checks,c)
      for(const [slot,q] of Object.entries(d)){
        const ref=expected.macro[kind][k+'/'+slot].extended
        assert.equal(q.total.rides,ref.rides)
        if(name==='base')assert.equal(q.total.onTime,ref.correct)
        const dest=(devices[kind]??={})[k+'/'+slot]??={way:q.way}
        dest[name]={rides:q.total.rides,onTime:q.total.onTime}
      }
      delete obj[name].devices
    }
    sum(failed,obj.changes.failed??{})
    for(const [category,t] of Object.entries(obj.changes))
      sum((totals[kind].changes??={})[category]??={},t)
  }
  assert.deepEqual(source,pins());assert.deepEqual(code,stamps())
  assert.deepEqual(failed,get('../lift_residual/'+prefix+'.json').missed.stage)
  for(const k of ['centre','side']){
    assert.equal(Object.keys(devices[k]).length,46)
    assert.equal(totals[k].changes.controls.attempts,452)
  }
  return {prefix,synthetic:true,fieldVerified:false,groups,totals,devices}
}
if(process.argv.includes('--distance-reserve')){
  const prefix=process.argv.includes('--fresh')?'fresh':'base'
  const data=await audit(prefix)
  const target=new URL(prefix+'.json',import.meta.url)
  if(existsSync(target))assert.deepEqual(JSON.parse(readFileSync(target)),data)
  else writeFileSync(target,JSON.stringify(data,null,2)+'\n',{flag:'wx'})
  console.log(prefix,'passed')
}
