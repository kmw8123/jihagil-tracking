import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {sum,count,read,pins} from '../direction_audit/run.mjs'
import {get,stamps} from '../lift_history/run.mjs'
import {history} from '../lift_history/model.mjs'
import {distance} from '../surface.mjs'
import {load as reference} from '../corridor_display/run.mjs'

export const load=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export function fingerprint(files){
  return Object.fromEntries(files.map(file=>[file,createHash('sha256').update(readFileSync(new URL(file,import.meta.url))).digest('hex')]))
}
export function save(name,result){
  const url=new URL(name,import.meta.url)
  if(existsSync(url))assert.deepEqual(load(name),result)
  else writeFileSync(url,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
}
export async function dataset(i,n,callback){
  const seen={},lookup={}
  let index=0
  await visitCore(row=>{
    const {map,mode,origin,observations}=row
    const key=map.key+'_'+mode
    const set=seen[key]??=new Set()
    const token=JSON.stringify([origin,observations])
    if(set.has(token))return
    const seq=set.size
    set.add(token)
    const ids=lookup[key]??=new Map()
    for(const e of row.events)if(e.link&&!ids.has(e.link.directionId))
      ids.set(e.link.directionId,{code:'v'+ids.size,first:seq,way:e.link.to.point[1]>e.link.from.point[1]?'up':'down'})
    if(index++%n!==i)return
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)}))
      for(const tag of ['base','fresh']){
        const seed=(tag==='fresh'?813711:193101)+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
        callback({r,ids,tag,kind,key,seed,seq})
      }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(index,281)
}
export function gateCase(r,path){
  const g=r.events.find(e=>e.kind==='gate')
  const out=path.flatMap(({event:e},i)=>e?.kind==='gate'?[{i,e}]:[])
  const label=!out.length?'missed':out.length>1?'multiple':
    !out[0].e.to.paid||out[0].e.bankIndex!==g.bankIndex?'wrongBank':out[0].i<g.sample?'early':'correct'
  return {g,out,label}
}
export function classify(r,path,flags,restored,container){
  const {g,out,label}=gateCase(r,path)
  const result=container[label]??={}
  const all=container.total??={}
  const c={walks:1,restored:+Number.isFinite(restored),ticks:0,lags:0,leads:0,restoredTicks:0,restoredLag:0,
    streaks:0,restoredStreaks:0,paidNear:0,near5:0,near5Paid:0,wasPaid:0,wasFree:0,nearRestored:0}
  let streak=0,prior=-2,priorRest=-2,closest=Infinity
  for(const [i,t] of r.truth.entries()){
    const p=path[i]
    if(!t||p.pending||p.floor!==t.floor||p.paid===t.paid)continue
    assert.equal(t.paid,i>=g.sample)
    if(distance(t.point,p.point)<=5){c.paidNear++;continue}
    c.ticks++
    if(t.paid)c.lags++
    else c.leads++
    if(i>prior+1){c.streaks++;streak=0}
    prior=i;streak++
    c.near5+=+flags[i].near
    c.near5Paid+=+flags[i].legal
    if(i>=restored){
      c.restoredTicks++
      c.restoredLag+=+t.paid
      if(i>priorRest+1)c.restoredStreaks++
      priorRest=i
      c.nearRestored+=+flags[i].legal
      closest=Math.min(closest,Math.abs(i-g.sample))
    }
    if(flags[i].paid)c.wasPaid++
    if(flags[i].free)c.wasFree++
  }
  c.affected=+(c.ticks>0)
  c.affectedRestored=+(c.restoredTicks>0)
  c.nearGateRestored=+(closest<=10)
  c.restoredBeforeGate=+(c.restoredTicks>0&&restored<g.sample)
  if(out.length===1&&c.restoredTicks>0){
    const dt=out[0].i-g.sample
    c[dt<0?'ahead':dt<=10?'under5s':dt<=40?'under20s':'over20s']=1
  }
  for(const stats of [result,all])sum(stats,c)
}

const files=['audit.mjs','PLAN.md','../corridor_graph/model.mjs','../corridor_turn/model.mjs','../lift_history/model.mjs']
async function audit(i){
  assert.deepEqual(read('batch'+i+'.json').source,pins())
  const code=fingerprint(files),results={}
  await dataset(i,6,({r,ids,tag,kind,key,seed})=>{
    const root=results[tag]??={},group=root[key]??={},section=group[kind]??={t:{},devices:{},cases:{}}
    const samples=perturb(r.observations,seed)
    const f=history({graph:r.graph,origin:r.origin,prior})
    const path=[],flags=[]
    let first=-1
    for(const [j,{ms,delta,pressure}] of samples.entries()){
      const p=f.step({ms,pressure,delta:delta.slice()})
      if(first<0&&!f.beam.length)first=j
      path.push(p)
      const truth=r.truth[j]
      if(!truth||p.pending||p.floor!==truth.floor||truth.paid===p.paid)continue
      const close=f.beam.filter(q=>q.floor===truth.floor&&distance(q.point,truth.point)<=5)
      flags[j]={near:!!close.length,legal:close.some(q=>q.paid===truth.paid),free:f.beam.some(q=>!q.paid),paid:f.beam.some(q=>q.paid)}
    }
    classify(r,path,flags,(f.attempts[0]?.ms??Infinity)/500,section.cases)
    sum(section.t,count(path,r,first,section.devices,ids))
  })
  for(const [tag,groups] of Object.entries(results)){
    const ref=get(tag+i+'.json'),d=reference(tag+i+'.json')
    assert.deepEqual(ref.code,stamps())
    for(const [k,g] of Object.entries(groups))for(const [kind,q] of Object.entries(g)){
      const before=ref.groups[k][kind].extended,z=d.groups[k][kind]
      assert.deepEqual(q.t,before.total)
      assert.deepEqual(q.devices,before.devices)
      assert.equal(q.cases.total.ticks,z.all.shape.zone??0)
      assert.equal(q.cases.total.restoredTicks,z.recovered?.shape.zone??0)
      assert.equal(q.cases.correct?.walks??0,q.t.gate)
    }
  }
  assert.deepEqual(code,fingerprint(files))
  save('part'+i+'.json',{i,code,results,synthetic:true,fieldVerified:false})
}
export function collect(){
  const output={synthetic:true,fieldVerified:false,code:fingerprint(files),results:{}}
  for(let i=0;i<6;i++){
    const part=load('part'+i+'.json')
    assert.deepEqual(part.code,output.code)
    assert.equal(i,part.i)
    for(const [tag,groups] of Object.entries(part.results)){
      const o=output.results[tag]??={all:{},groups:{},position:{}}
      for(const [k,g] of Object.entries(groups))for(const [pos,b] of Object.entries(g)){
        for(const z of [o.all,o.groups[k]??={},o.position[pos]??={}])
          for(const [v,q] of Object.entries(b.cases))sum(z[v]??={},q)
      }
    }
  }
  for(const [tag,z] of Object.entries(output.results)){
    assert.equal(z.all.total.walks,562)
    assert.equal(z.all.total.restoredTicks,tag==='base'?238:138)
    console.log(tag,z.all)
  }
  save('summary.json',output)
}
const part=process.argv.find(x=>x.startsWith('--zone-part='))
if(part){
  const i=Number(part.split('=')[1])
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  await audit(i)
  console.log('done',i)
}
if(process.argv.includes('--zone-merge'))collect()
