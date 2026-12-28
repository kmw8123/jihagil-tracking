import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {paired} from '../terrain/measure.mjs'
import {read,sum,pins,count} from '../direction_audit/run.mjs'
import {simultaneous} from './model.mjs'

export const get=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export function stamps(){
  return Object.fromEntries(['PLAN.md','model.mjs','run.mjs','../lift_reserve/model.mjs','../lift_reserve/PLAN.md'].map(f=>[f,
    createHash('sha256').update(readFileSync(new URL(f,import.meta.url))).digest('hex')]))
}
export function parallelRun(input,samples){
  const f=simultaneous(input)
  const paths=f.cases.map(c=>({path:[],empty:[],attempts:c.attempts}))
  for(const {ms,pressure,delta} of samples){
    const out=f.step({ms,pressure,delta:delta.slice()})
    for(const [j,c] of f.cases.entries()){
      paths[j].path.push(out[j])
      paths[j].empty.push(!c.t.beam.length)
    }
  }
  return Object.fromEntries(f.cases.map((c,j)=>[c.name,paths[j]]))
}
export function measure(run,row,out,ids,baseline){
  const {path,empty,attempts}=run
  const v=count(path,row,empty.indexOf(true),out.devices,ids)
  const miss=v.missed+v.absent+v.wrongXY+v.wrongFloor+v.both
  assert.equal(v.hit5+miss,v.points)
  assert.equal(v.onTime,v.correct5s)
  assert.equal(v.dropped,v.open+v.recovered)
  sum(out.total,v)
  const {gained,lost}=paired(row.truth,baseline.path,path)
  const r={gained,lost,touched:+!!attempts.length,attempts:attempts.length,restored:0,near:0,
    previous:0,reverse:0,far:0,noMatch:0,wrong:0,overdue:0,correct:0,additionalEarly:0,extraWrongGate:0,
    terminal:+empty.at(-1),priorDead:0,empty:empty.filter(Boolean).length}
  for(const e of row.events){
    if(e.kind==='gate')continue
    let j=e.sample-1
    while(j>0&&!row.truth[j])j--
    r.priorDead+=+empty[j]
  }
  for(const a of attempts){
    const i=a.ms/500
    assert.ok(empty[i-1])
    r.restored+=+!empty[i]
    r.previous+=+(a.k>0)
    r.reverse+=+(a.sign===-1)
    r.far+=+(a.d>5)
    r.near+=+(a.d<=1.5)
    const event=row.events.findLast(e=>e.kind==='elevator'&&e.sample<i)
    if(!event||i-event.sample>10||event.link.directionId!==a.id)r.noMatch++
    const j=path.findIndex((q,k)=>k>=i&&q.event?.kind==='elevator')
    if(j<0||j-i>10)r.overdue++
    else if(event&&j>=event.sample&&j-event.sample<=10&&path[j].event.directionId===event.link.directionId)r.correct++
    else r.wrong++
  }
  if(attempts.length){
    const first=attempts[0].ms/500
    const gate=row.events.find(e=>e.kind==='gate')
    for(const [i,q] of path.entries()){
      if(i<first||!q.event)continue
      if(q.event.kind==='gate'){
        if(!gate||q.event.bankIndex!==gate.bankIndex||i<gate.sample)r.extraWrongGate++
      }else if(!row.events.some(e=>e.link?.directionId===q.event.directionId&&i>=e.sample))r.additionalEarly++
    }
  }
  if(!attempts.length)assert.deepEqual(path,baseline.path)
  sum(out.checks,r)
}

export async function part(i,fresh=false){
  const src=read('batch'+i+'.json')
  assert.deepEqual(src.source,pins())
  const code=stamps(),seen={},lookup={},groups={}
  let index=0
  await visitCore(row=>{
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
    if(index++%6!==i)return
    const seed=(fresh?813711:193101)+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const group=groups[key]??={}
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const section=group[kind]??={}
      const input={graph,origin,prior},samples=perturb(r.observations,seed)
      const runs=parallelRun(input,samples)
      for(const [name,outcome] of Object.entries(runs)){
        measure(outcome,r,section[name]??={total:{},devices:{},checks:{}},ids,runs.turn)
      }
    }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(index,281)
  for(const [k,b] of Object.entries(groups))for(const [kind,obj] of Object.entries(b)){
    if(!fresh)for(const f of ['total','devices'])assert.deepEqual(obj.turn[f],src.groups[k][kind].after[f])
    for(const arm of Object.values(obj)){
      const t=arm.total,c=arm.checks
      assert.equal(t.hit5,obj.turn.total.hit5+c.gained-c.lost)
      assert.equal(c.attempts,c.overdue+c.correct+c.wrong)
      for(const [slot,d] of Object.entries(arm.devices))assert.equal(d.total.rides,src.groups[k][kind].after.devices[slot].total.rides)
    }
  }
  assert.deepEqual(code,stamps())
  assert.deepEqual(src.source,pins())
  return {part:i,fresh,synthetic:true,fieldVerified:false,groups,code}
}
const arg=process.argv.find(v=>v.startsWith('--history='))
if(arg){
  const i=Number(arg.split('=')[1]),fresh=process.argv.includes('--fresh')
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  const d=await part(i,fresh)
  writeFileSync(new URL((fresh?'fresh':'base')+i+'.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
  console.log(i,fresh,Object.values(d.groups).flatMap(z=>Object.values(z)).reduce((a,b)=>a+b.extended.checks.previous,0))
}
