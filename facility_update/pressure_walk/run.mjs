import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {count,sum} from '../direction_audit/run.mjs'
import {dataset,fingerprint,save,load} from '../gate_timing/audit.mjs'
import {paired} from '../terrain/measure.mjs'
import {passage} from '../joint_passage/model.mjs'
import {stamp as prefix,trace} from '../hybrid_passage/run.mjs'
import {fare} from '../gate_memory/run.mjs'
import {reference} from '../hybrid_passage/model.mjs'
import {fast} from './model.mjs'
export const dir='../pressure_walk/'
export const stamp=()=>({...fingerprint(['PLAN.md','run.mjs','source.py','model.mjs'].map(f=>dir+f)),all:prefix()})
export function source(){
  const cmd='import json;from facility_update.pressure_walk.source import profile;print(json.dumps(profile(),allow_nan=False))'
  const q=JSON.parse(execFileSync('python',['-B','-c',cmd],{encoding:'utf8',windowsHide:true,
    cwd:fileURLToPath(new URL('../../',import.meta.url))}))
  assert.equal(q.meta.fingerprint,'c2c39a325d61a9cd42972be8c3eb27f8a97b737c2b351e2a3789d1a2e10d77bb')
  const ref=load('../hybrid_passage/summary.json')
  assert.deepEqual(ref.code,prefix())
  q.meta.limit=ref.meta.limit
  return q
}
export function slice(obs,ratio,index,seed){
  assert.ok(obs.length<=ratio.length&&obs.length)
  const start=index*97%(ratio.length-obs.length+1)
  const clean=[],noisy=[],motion=perturb(obs,seed),stats={above45:0,above135:0,ticks:0}
  for(const [j,s] of obs.entries()){
    const f=ratio[start+j]/ratio[start]
    assert.ok(Number.isFinite(f)&&f>0)
    const h=Math.abs(8434.5*Math.log(f))
    stats.ticks++
    stats.above45+=+(h>.45)
    stats.above135+=+(h>1.35)
    clean.push({ms:s.ms,delta:s.delta,pressure:s.pressure*f})
    noisy.push({ms:s.ms,delta:motion[j].delta,pressure:s.pressure*f})
  }
  return {clean,noisy,stats}
}
const models={raw:passage,slow:reference,fast}
export function check(q){
  for(const name of Object.keys(models)){
    const t=q[name].t
    assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongXY+t.wrongFloor+t.both)
    assert.equal(t.points,q.stats.ticks)
    assert.equal(t.runs,t.gate+t.gateWrong+(q[name].fare.missed??0))
    assert.equal(t.onTime,t.correct5s)
    assert.equal(t.dropped,t.open+t.recovered)
    const {gained,lost}=q[name].change
    assert.equal(t.hit5,q.raw.t.hit5+gained-lost)
  }
}
function measure({r,ids,seed,key},q,p,index){
  const input={graph:r.graph,origin:r.origin,prior}
  const s=slice(r.observations,p.ratio,index,seed)
  for(const kind of ['clean','noisy']){
    const a=(q[kind]??={})[key]??={stats:{}}
    sum(a.stats,s.stats)
    let base
    for(const [name,make] of Object.entries(models)){
      const b=a[name]??={t:{},devices:{},fare:{},change:{}}
      const f=name==='raw'?passage(input):make(input,p.meta.limit)
      const result=trace(f,s[kind])
      base??=result.path
      sum(b.t,count(result.path,r,result.first,b.devices,ids))
      sum(b.fare,fare(r,result))
      const {gained,lost}=paired(r.truth,base,result.path)
      sum(b.change,{gained,lost,better:+(gained>lost),worse:+(gained<lost),same:+(gained===lost)})
    }
  }
}
async function run(i){
  const code=stamp(),p=source(),groups={}
  let j=0
  await dataset(i,6,x=>{
    if(x.tag!=='base'||x.kind!=='centre')return
    measure(x,groups,p,i+6*j++)
  })
  assert.equal(j,i===5?46:47)
  for(const z of Object.values(groups))for(const a of Object.values(z))check(a)
  assert.deepEqual(code,stamp())
  save(dir+'part'+i+'.json',{code,meta:p.meta,i,synthetic:true,fieldVerified:false,groups})
}
const arg=process.argv.find(x=>x.startsWith('--continuous-part='))
if(arg){
  const i=Number(arg.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  await run(i)
  console.log(i,'verified')
}
