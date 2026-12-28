import assert from 'node:assert/strict'
import {dataset,load,save,fingerprint} from '../gate_timing/audit.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {distance} from '../surface.mjs'
import {count} from '../direction_audit/run.mjs'
import {paired} from '../terrain/measure.mjs'
import {reference} from '../hybrid_passage/model.mjs'
import {passage} from '../joint_passage/model.mjs'
import {dir,source,slice,stamp} from './run.mjs'

const mark=(p,t)=>!t?'unscored':p.pending||p.floor==null||!p.point?.every(Number.isFinite)?'missing':
  p.floor!==t.floor?'floor':distance(p.point,t.point)>5?'horizontal':'hit'
function follow(tracker,obs){
  const path=[],updates=[]
  let first=-1
  for(const [i,{ms,pressure,delta}] of obs.entries()){
    const n=tracker.diag?.updates
    path.push(tracker.step({ms,pressure,delta:delta.slice()}))
    if(n!==tracker.diag?.updates)updates.push(i)
    if(first<0&&!tracker.beam.length)first=i
  }
  return {path,first,updates}
}
// The cross-check starts after both traces have been emitted. No reference or event reaches follow().
function assess({r,ids,key,seq,seed},index,p){
  const input={graph:r.graph,origin:r.origin,prior}
  const {noisy}=slice(r.observations,p.ratio,index,seed)
  const a=follow(passage(input),noisy)
  const b=follow(reference(input,p.meta.limit),noisy)
  const {gained,lost}=paired(r.truth,a.path,b.path)
  if(lost<=gained)return {gained,lost}
  const failures={}
  let start=-1
  for(const [i,t] of r.truth.entries()){
    if(mark(a.path[i],t)!=='hit')continue
    const f=mark(b.path[i],t)
    if(f==='hit')continue
    if(start<0)start=i
    failures[f]=(failures[f]??0)+1
  }
  assert.equal(Object.values(failures).reduce((s,v)=>s+v,0),lost)
  const last=b.updates.filter(t=>t<start).at(-1)
  assert.ok(last!==undefined)
  const vertical=r.events.filter(v=>v.kind!=='gate').map(v=>{
    let begin=v.sample
    while(begin>0&&!r.truth[begin-1])begin--
    const {way,code}=ids.get(v.link.directionId)
    return {begin,land:v.sample,code,way}
  })
  assert.ok(vertical.length>0)
  const prev=vertical.filter(v=>v.land<=start).at(-1),next=vertical.find(v=>v.begin>start)
  const phase=prev&&start<=prev.land+10?'justLanded':next?'beforeRide':'afterRide'
  const score=z=>{
    const t=count(z.path,r,z.first,{},ids)
    return {hit:t.hit5,onTime:t.onTime,finish:t.all,unresolved:t.open}
  }
  const raw=score(a),slow=score(b)
  assert.equal(raw.hit-slow.hit,lost-gained)
  return {gained,lost,case:{key,seq,index,gained,lost,failures,phase,
    halfTicksSinceUpdate:start-last,raw,slow}}
}
export function pin(){return {...fingerprint([dir+'loss.mjs']),experiment:stamp()}}
export async function replay(i){
  const code=pin(),part=load(dir+'part'+i+'.json')
  assert.deepEqual(part.code,code.experiment)
  const stats={},cases=[],p=source()
  assert.deepEqual(p.meta,part.meta)
  let j=0
  await dataset(i,6,x=>{
    if(x.kind!=='centre'||x.tag!=='base')return
    const index=i+6*j++
    if(!part.groups.noisy[x.key].slow.change.worse)return
    const s=stats[x.key]??={gained:0,lost:0,better:0,worse:0,same:0}
    const z=assess(x,index,p)
    s.gained+=z.gained;s.lost+=z.lost
    s[z.gained>z.lost?'better':z.lost>z.gained?'worse':'same']++
    if(z.case)cases.push(z.case)
  })
  for(const [key,v] of Object.entries(part.groups.noisy)){
    if(v.slow.change.worse)assert.deepEqual(stats[key],v.slow.change)
  }
  assert.deepEqual(code,pin())
  return {code,synthetic:true,fieldVerified:false,i,cases}
}
const arg=process.argv.find(x=>x.startsWith('--loss-part='))
if(arg){
  const i=Number(arg.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>0&&i<6)
  const out=await replay(i)
  save(dir+'loss'+i+'.json',out)
  console.log(i,out.cases.length,'verified')
}
