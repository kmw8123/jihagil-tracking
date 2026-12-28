import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {prior} from '../floor_bank/experiment.mjs'
import {count,sum} from '../direction_audit/run.mjs'
import {dataset,fingerprint,save,load} from '../gate_timing/audit.mjs'
import {paired} from '../terrain/measure.mjs'
import {passage} from '../joint_passage/model.mjs'
import {stamp as jointStamp} from '../joint_passage/run.mjs'
import {fare} from '../gate_memory/run.mjs'
import {norm} from '../surface.mjs'
import {reference} from './model.mjs'

export const dir='../hybrid_passage/'
export const stamp=()=>({...fingerprint(['PLAN.md','run.mjs','source.py','model.mjs'].map(f=>dir+f)),joint:jointStamp()})
export function nativeErrors(){
  const cmd='import json;from facility_update.hybrid_passage.source import build;print(json.dumps(build(),allow_nan=False))'
  const data=JSON.parse(execFileSync('python',['-B','-c',cmd],{encoding:'utf8',
    cwd:fileURLToPath(new URL('../../',import.meta.url)),windowsHide:true}))
  assert.equal(data.groups.flat().length,199)
  assert.equal(data.meta.residualHash,'a7b22a089b09610b0df6583f0643de0e004fd8864e39d915d295061444631b90')
  return data
}
// Offline perturbation only. No input chosen by floor, event or tracker success.
export function disturb(obs,groups,index){
  let g=index%groups.length,j=31*index%groups[g].length,n=0,drift=0
  const counts={ticks:0,clipped:0,stopped:0,blocks:0,above45cm:0,above135cm:0}
  const joint=[],horizontal=[],barometer=[]
  for(const [i,{ms,pressure,delta}] of obs.entries()){
    const [a,b,h]=groups[g][j], [x,y]=delta
    const d=[a*x-b*y,b*x+a*y],m=norm(d)
    assert.ok(h.length&&Number.isFinite(m))
    if(i){
      if(!n)counts.blocks++
      drift+=h[n++]
      if(n===h.length){
        n=0
        if(++j===groups[g].length){j=0;g=(g+1)%groups.length}
      }
    }
    if(m>1.5)counts.clipped++
    if(!m)counts.stopped++
    counts.ticks++
    counts.above45cm+=+(Math.abs(drift)>.45)
    counts.above135cm+=+(Math.abs(drift)>1.35)
    const vector=m>1.5?d.map(v=>v*1.5/m):d
    const p=pressure*Math.exp(-drift/8434.5)
    horizontal.push({ms,pressure,delta:vector})
    barometer.push({ms,pressure:p,delta})
    joint.push({ms,pressure:p,delta:vector})
  }
  return {joint,horizontal,barometer,counts}
}
export function trace(f,obs){
  const path=[]
  let first=-1
  for(const [j,{ms,pressure,delta}] of obs.entries()){
    path.push(f.step({ms,pressure,delta:delta.slice()}))
    if(first===-1&&!f.beam.length)first=j
  }
  return {path,first,at:(f.attempts[0]?.ms??Infinity)/500}
}
const arms=['horizontal','barometer','joint','corrected']
function runOne(x,noise,index,out){
  const {r,ids,key}=x
  const z=out[key]??={perturbed:{},correction:{},paired:{}}
  const input={graph:r.graph,origin:r.origin,prior}
  const signal=disturb(r.observations,noise.groups,index)
  sum(z.perturbed,signal.counts)
  const session=reference(input,noise.meta.limit)
  const paths={}
  for(const name of arms){
    const b=z[name]??={t:{},fare:{},devices:{}}
    const adjust=name==='corrected'
    const v=trace(adjust?session:passage(input),signal[adjust?'joint':name])
    sum(b.t,count(v.path,r,v.first,b.devices,ids))
    sum(b.fare,fare(r,v))
    paths[name]=v.path
  }
  const {updates,max_m}=session.diag
  sum(z.correction,{updates,any:+!!updates,over1m:+(max_m>1),over2m:+(max_m>2)})
  const {gained,lost}=paired(r.truth,paths.joint,paths.corrected)
  sum(z.paired,{gained,lost,better:+(gained>lost),worse:+(gained<lost),same:+(gained===lost)})
}
export function check(z){
  for(const k of arms){
    const t=z[k].t
    assert.equal(t.points,z.perturbed.ticks)
    assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongXY+t.wrongFloor+t.both)
    assert.equal(t.open,t.dropped-t.recovered)
    assert.equal(t.onTime,t.correct5s)
    assert.equal(t.gate,z[k].fare.correct??0)
  }
  assert.equal(z.joint.t.hit5+z.paired.gained-z.paired.lost,z.corrected.t.hit5)
  assert.equal(z.paired.better+z.paired.worse+z.paired.same,z.corrected.t.runs)
}
async function run(i){
  const code=stamp(),groups={}
  const noise=nativeErrors()
  let index=0
  await dataset(i,4,x=>{
    if(x.tag!=='base'||x.kind!=='centre')return
    runOne(x,noise,i+4*index++,groups)
  })
  assert.equal(index,i===0?71:70)
  for(const r of Object.values(groups))check(r)
  assert.deepEqual(code,stamp())
  save(dir+'part'+i+'.json',{code,meta:noise.meta,i,synthetic:true,fieldVerified:false,groups})
}
const arg=process.argv.find(x=>x.startsWith('--hybrid-part='))
if(arg){
  const i=Number(arg.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>=0&&i<4)
  await run(i)
  console.log(i,'verified')
}
