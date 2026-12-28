import assert from 'node:assert/strict'
import {dataset,load,save,fingerprint} from '../gate_timing/audit.mjs'
import {count,sum,pins,read} from '../direction_audit/run.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {avoid,reject} from '../approach_graph/offset.mjs'
import {display} from '../corridor_display/model.mjs'
import {fare,stamp as gateStamp} from '../gate_memory/run.mjs'
import {trial as gateOnly} from '../gate_memory/model.mjs'
import {controls} from '../lift_distance/run.mjs'
import {pair} from '../lift_distance/model.mjs'
import {history} from '../lift_history/model.mjs'
import {distance,norm} from '../surface.mjs'
import {passage} from './model.mjs'

export const dir='../joint_passage/'
export const stamp=()=>({...fingerprint(['../gate_memory/model.mjs','../gate_turn/model.mjs','../lift_distance/model.mjs',
  '../lift_distance/run.mjs','../lift_history/model.mjs','../lift_reserve/model.mjs','../corridor_display/model.mjs',
  '../gate_memory/run.mjs','../direction_audit/run.mjs','audit.mjs',dir+'PLAN.md',dir+'run.mjs',dir+'model.mjs']),
  reference:pins()})

const armNames=['baseline','gate','lift','joint']
function timed(track,observations,render){
  const path=[],panels={},checks=new Map()
  let first=-1
  for(const [i,{ms,pressure,delta}] of observations.entries()){
    if(render&&norm(delta)>1e-8){
      const c=track.diagnostic
      if(c.stop)checks.set(i,{...c,delta})
    }
    const q=track.step({ms,pressure,delta:delta.slice()})
    if(!track.beam.length&&first===-1)first=i
    path.push(q)
    if(render){
      const alt=render(q,track.beam)
      for(const key of ['centre','limited','combined'])(panels[key]??=[]).push(alt[key])
    }
  }
  return {path,first,at:(track.attempts[0]?.ms??Infinity)/500,checks,panels}
}
export function runArms(input,samples,independent=false,render=true){
  const tracker=passage(input)
  const joint=timed(tracker,samples,render?display(input.graph):null)
  let gate,lift,baseline
  // No alternate was ever inserted, so its presence had no effect.
  if(!tracker.offered)lift=joint
  if(!tracker.extra.length)gate=joint
  if(gate===joint&&lift===joint)baseline=joint
  if(!gate||independent){
    const direct=timed(gateOnly(input),samples)
    if(gate)assert.deepEqual(gate.path,direct.path)
    gate=direct
  }
  if(!lift||!baseline||independent){
    const f=pair(input)
    const twins=f.cases.map(c=>({path:[],first:-1}))
    for(const [i,{ms,pressure,delta}] of samples.entries()){
      const out=f.step({ms,pressure,delta:delta.slice()})
      for(const [j,c] of f.cases.entries()){
        twins[j].path.push(out[j])
        if(!c.t.beam.length&&twins[j].first===-1)twins[j].first=i
      }
    }
    for(const [i,t] of twins.entries())t.at=(f.cases[i].attempts[0]?.ms??Infinity)/500
    if(lift)assert.deepEqual(lift.path,twins[1].path)
    if(baseline)assert.deepEqual(baseline.path,twins[0].path)
    ;[baseline,lift]=twins
  }
  if(independent)assert.deepEqual(timed(history(input),samples).path,baseline.path)
  const start=Math.min(tracker.first??Infinity,tracker.extra[0]??Infinity)
  for(let i=0;i<samples.length&&samples[i].ms<start;i++)assert.deepEqual(baseline.path[i],joint.path[i])
  return {baseline,gate,lift,joint,extra:tracker.extra,offered:tracker.offered,
    remembered:tracker.remembered,independent}
}

const valid=(p,t,r)=>t&&!p.pending&&t.floor===p.floor&&distance(p.point,t.point)<=r
export function contrast(row,runs){
  const v={hit3:{},hit5:{},legal:{},gate:{},ride:{}}
  const paths=armNames.map(k=>runs[k].path)
  const add=(z,flags)=>{const key=flags.map(Number).join('');z[key]=(z[key]??0)+1}
  for(const [i,t] of row.truth.entries()){
    const pts=paths.map(p=>p[i])
    const ok=pts.map(p=>!!valid(p,t,5))
    add(v.hit5,ok)
    add(v.hit3,pts.map(p=>!!valid(p,t,3)))
    add(v.legal,pts.map((p,j)=>ok[j]&&p.paid===t.paid))
  }
  const emitted=paths.map(path=>path.flatMap((q,i)=>q.event?[{i,e:q.event}]:[]))
  for(const e of row.events){
    if(e.kind==='gate'){
      add(v.gate,emitted.map(a=>{
        const g=a.filter(x=>x.e.kind==='gate')
        return g.length===1&&g[0].i>=e.sample&&g[0].e.bankIndex===e.bankIndex&&g[0].e.to.paid===true
      }))
    }else{
      add(v.ride,emitted.map(a=>{
        const j=a.findIndex(x=>x.i>=e.sample&&x.i<=e.sample+10&&x.e.directionId===e.link.directionId)
        if(j<0)return false
        a.splice(j,1)
        return true
      }))
    }
  }
  return v
}
export function combine(out,src){
  for(const [k,v] of Object.entries(src)){
    if(typeof v==='number'){
      assert.ok(Number.isFinite(v))
      out[k]=(out[k]??0)+v
    }else combine(out[k]??={},v)
  }
  return out
}

export function check(b){
  for(const [i,key] of armNames.entries()){
    const t=b[key].t
    for(const [field,n] of Object.entries({hit3:t.hit3,hit5:t.hit5,legal:t.hit5-b[key].fare.zoneNear,gate:t.gate,ride:t.onTime})){
      const a=Object.entries(b.jointHits[field])
      assert.equal(a.reduce((x,[s,v])=>x+Number(s[i])*v,0),n,field+' '+key)
      assert.equal(a.reduce((x,[s,v])=>x+v,0),field==='gate'?t.runs:field==='ride'?t.rides:t.points)
    }
    assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongFloor+t.wrongXY+t.both)
    assert.equal(t.open,t.dropped-t.recovered)
    assert.equal(t.onTime,t.correct5s)
  }
  for(const t of Object.values(b.panel)){
    for(const key of ['points','missed','absent','gate','gateEarly','gateWrong','onTime','calls'])
      assert.equal(t[key],b.joint.t[key])
    assert.equal(t.wrongFloor+t.both,b.joint.t.wrongFloor+b.joint.t.both)
  }
}
function measure({r,ids,kind,key,seed,seq},out){
  const input={graph:r.graph,origin:r.origin,prior},samples=perturb(r.observations,seed)
  const z=(out[key]??={})[kind]??={jointHits:{},activity:{},panel:{},controls:{},avoids:{},devices:{}}
  const runs=runArms(input,samples,seq%10===0)
  combine(z.jointHits,contrast(r,runs))
  sum(z.activity,{direct:+runs.independent,offered:+!!runs.offered,remembered:+!!runs.remembered,
    extended:+!!runs.extra.length,extra:runs.extra.length,both:+!!(runs.offered&&runs.extra.length)})
  for(const k of armNames){
    const v=runs[k]
    const dest=z[k]??={t:{},fare:{}}
    const devices={}
    sum(dest.t,count(v.path,r,v.first,devices,ids))
    sum(dest.fare,fare(r,v))
    for(const [id,a] of Object.entries(devices)){
      const slot=z.devices[id]??={way:a.way}
      assert.equal(slot.way,a.way)
      sum(slot[k]??={},{rides:a.total.rides,onTime:a.total.onTime})
    }
  }
  for(const [k,path] of Object.entries(runs.joint.panels)){
    const metrics=count(path,r,runs.joint.first,{},ids)
    sum(z.panel[k]??={},metrics)
  }
  for(const e of r.events){
    if(e.kind!=='elevator')continue
    const q=runs.joint.checks.get(e.sample+1)
    sum(z.controls,q?controls(input.graph,q):{attempts:1,available:0})
  }
  if(kind!=='centre'||seq%10)return
  for(const name of ['stop','parallel','back']){
    const q=avoid(r,name),group=z.avoids[name]??={skip:0}
    if(!q){group.skip++;continue}
    const paths=runArms(input,perturb(q.data,seed),false,false)
    for(const k of armNames)sum(group[k]??={},{n:1,...reject(q,paths[k].path)})
  }
}
async function run(i){
  const code=stamp(),src=load('../gate_memory/part'+i+'.json'),results={}
  assert.deepEqual(src.code,gateStamp())
  assert.deepEqual(read('batch'+i+'.json').source,code.reference)
  await dataset(i,6,x=>measure(x,results[x.tag]??={}))
  for(const [tag,b] of Object.entries(results))for(const [key,g] of Object.entries(b))
    for(const [pos,z] of Object.entries(g)){
      const ref=src.results[tag][key][pos]
      check(z)
      for(const [k,prev] of [['baseline',ref.before],['gate',ref.after]]){
        assert.deepEqual(z[k].t,prev.t)
        assert.deepEqual(z[k].fare,prev.fare)
        for(const [id,a] of Object.entries(prev.devices)){
          assert.equal(z.devices[id].way,a.way)
          assert.equal(z.devices[id][k].rides,a.total.rides)
          assert.equal(z.devices[id][k].onTime,a.total.onTime)
        }
      }
      for(const [k,rec] of Object.entries(ref.avoids)){
        assert.deepEqual(z.avoids[k].baseline,rec.before)
        assert.deepEqual(z.avoids[k].gate,rec.after)
      }
    }
  assert.deepEqual(stamp(),code)
  save(dir+'part'+i+'.json',{i,code,synthetic:true,fieldVerified:false,results})
}
const arg=process.argv.find(x=>x.startsWith('--joint-part='))
if(arg){
  const i=Number(arg.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  await run(i)
  console.log(i,'verified')
}
