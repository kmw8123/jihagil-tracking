import assert from 'node:assert/strict'
import {dataset,fingerprint,save,load,gateCase} from '../gate_timing/audit.mjs'
import {count,sum} from '../direction_audit/run.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {paired} from '../terrain/measure.mjs'
import {avoid,reject} from '../approach_graph/offset.mjs'
import {history} from '../lift_history/model.mjs'
import {distance} from '../surface.mjs'
import {trial} from './model.mjs'

export const stamp=()=>fingerprint(['../gate_turn/model.mjs','../gate_memory/PLAN.md','../gate_memory/run.mjs','../gate_memory/model.mjs',
  '../approach_graph/offset.mjs','audit.mjs','../lift_history/model.mjs','../corridor_turn/model.mjs','../corridor_graph/model.mjs'])

function replay(input,samples,make){
  const f=make(input),path=[]
  let first=-1
  for(const [i,{ms,pressure,delta}] of samples.entries()){
    path.push(f.step({ms,pressure,delta:delta.slice()}))
    if(first<0&&!f.beam.length)first=i
  }
  return {path,first,at:(f.attempts[0]?.ms??Infinity)/500,remembered:f.remembered??0,offered:f.offered??0,start:f.first??Infinity}
}
function pair(input,samples){
  const after=replay(input,samples,trial)
  // An identical update with zero additional branches is the control.
  const before=after.offered?replay(input,samples,history):after
  if(after.offered){
    for(let i=0;i<after.start/500;i++)assert.deepEqual(before.path[i],after.path[i])
  }
  return {before,after}
}
export function fare(r,v){
  const c={zone:0,zoneRestored:0,zoneNear:0,lag:0,lead:0}
  for(const [i,t] of r.truth.entries()){
    const p=v.path[i]
    if(!t||p.pending||p.floor!==t.floor||p.paid===t.paid)continue
    if(distance(t.point,p.point)<=5){c.zoneNear++;continue}
    c.zone++
    c.zoneRestored+=+(i>=v.at)
    c[t.paid?'lag':'lead']++
  }
  c[gateCase(r,v.path).label]=1
  return c
}

function measure({r,ids,kind,key,seed,seq},out){
  const input={graph:r.graph,origin:r.origin,prior}
  const z=(out[key]??={})[kind]??={delta:{},avoids:{}}
  const runs=pair(input,perturb(r.observations,seed))
  for(const [k,v] of Object.entries(runs)){
    const dest=z[k]??={t:{},devices:{},fare:{}}
    sum(dest.t,count(v.path,r,v.first,dest.devices,ids))
    sum(dest.fare,fare(r,v))
  }
  const {gained,lost}=paired(r.truth,runs.before.path,runs.after.path)
  sum(z.delta,{gained,lost,remembered:+!!runs.after.remembered,offered:+!!runs.after.offered,better:+(gained>lost),worse:+(lost>gained),same:+(gained===lost)})
  if(kind!=='centre'||seq%10)return
  for(const name of ['stop','parallel','back']){
    const q=avoid(r,name),group=z.avoids[name]??={skip:0,before:{},after:{}}
    if(!q){group.skip++;continue}
    const paths=pair(input,perturb(q.data,seed))
    for(const k of ['before','after'])sum(group[k],{n:1,...reject(q,paths[k].path)})
  }
}

async function run(i){
  const code=stamp(),src=load('part'+i+'.json'),results={}
  for(const [k,v] of Object.entries(src.code))assert.equal(fingerprint([k])[k],v)
  await dataset(i,6,x=>measure(x,results[x.tag]??={}))
  for(const [tag,b] of Object.entries(results))for(const [key,g] of Object.entries(b))
    for(const [pos,z] of Object.entries(g)){
      const origin=src.results[tag][key][pos]
      assert.deepEqual(z.before.t,origin.t)
      assert.deepEqual(z.before.devices,origin.devices)
      assert.equal(z.before.fare.zone,origin.cases.total.ticks)
      assert.equal(z.before.fare.zoneRestored,origin.cases.total.restoredTicks)
      assert.equal(z.after.t.hit5,z.before.t.hit5+z.delta.gained-z.delta.lost)
      for(const {t} of [z.before,z.after]){
        assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongXY+t.wrongFloor+t.both)
        assert.equal(t.dropped,t.open+t.recovered)
        assert.equal(t.onTime,t.correct5s)
      }
    }
  assert.deepEqual(stamp(),code)
  save('../gate_memory/part'+i+'.json',{i,code,synthetic:true,fieldVerified:false,results})
}
const arg=process.argv.find(x=>x.startsWith('--memory-part='))
if(arg){
  const i=Number(arg.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  await run(i)
  console.log(i,'matched')
}
