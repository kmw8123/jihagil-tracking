import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {paired} from '../terrain/measure.mjs'
import {sum,count,read,pins} from '../direction_audit/run.mjs'
import {get,stamps} from '../lift_history/run.mjs'
import {history} from '../lift_history/model.mjs'
import {distance} from '../surface.mjs'
import {display} from './model.mjs'
import {observe,scores} from './diagnose.mjs'

export const load=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export function fingerprint(){
  const files=['PLAN.md','run.mjs','model.mjs','diagnose.mjs']
  return Object.fromEntries(files.map(file=>[file,createHash('sha256').update(readFileSync(new URL(file,import.meta.url))).digest('hex')]))
}
export function save(name,result){
  const url=new URL(name,import.meta.url)
  if(existsSync(url))assert.deepEqual(load(name),result)
  else writeFileSync(url,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
}
export const names=['original','centre','limited','combined']
export function effects(path,before,r,restored){
  const changes={changed:0,newJumps:0,fixedJumps:0,remainingJumps:0,restoredGain:0,restoredLoss:0,
    jumpsOnReturn:0,afterBlank:0,afterBlankFast:0,afterBlankFastOrig:0}
  const hit=(p,t)=>!p.pending&&p.floor===t.floor&&distance(p.point,t.point)<=5
  let prior=-1
  for(const [i,p] of path.entries()){
    const b=before[i]
    assert.ok(b.ms===p.ms&&b.pending===p.pending&&b.paid===p.paid&&b.floor===p.floor&&p.event===b.event)
    if(p.pending)continue
    const truth=r.truth[i]
    changes.changed+=+(distance(b.point,p.point)>.001)
    if(i>=restored&&truth){
      changes.restoredGain+=+(!hit(b,truth)&&hit(p,truth))
      changes.restoredLoss+=+(hit(b,truth)&&!hit(p,truth))
    }
    if(prior>=0&&path[prior].floor===p.floor){
      const dt=i-prior
      const left=distance(before[prior].point,b.point)>dt*1.5
      const right=distance(path[prior].point,p.point)>dt*1.5
      if(dt===1){
        changes.newJumps+=+(!left&&right)
        changes.fixedJumps+=+(left&&!right)
        changes.remainingJumps+=+(left&&right)
        changes.jumpsOnReturn+=+(i>=restored&&right)
      }else{
        changes.afterBlank++
        changes.afterBlankFast+=+right
        changes.afterBlankFastOrig+=+left
      }
    }
    prior=i
  }
  return {...changes,...paired(r.truth,before,path)}
}

function replay(row,r,seed,section,ids){
  const {origin,graph}=row
  const tracker=history({graph,origin,prior})
  const render=display(graph),paths=Object.fromEntries(names.map(k=>[k,[]]))
  let firstLost=-1,priorTop=null,since=Infinity
  const samples=perturb(r.observations,seed)
  for(const [i,{ms,delta,pressure}] of samples.entries()){
    const p=tracker.step({ms,pressure,delta:delta.slice()})
    if(firstLost<0&&!tracker.beam.length)firstLost=i
    if(tracker.attempts.at(-1)?.ms===ms)since=0
    const out=render(p,tracker.beam)
    const prior=paths.original.at(-1)
    observe(section.all??=scores(),row,r,i,tracker.beam,since,out,priorTop,prior)
    if(since<Infinity)observe(section.recovered??=scores(),row,r,i,tracker.beam,since,out,priorTop,prior)
    for(const k of names)paths[k].push(out[k])
    priorTop=tracker.beam[0]
    since++
  }
  const index=tracker.attempts.length?tracker.attempts[0].ms/500:Infinity
  for(const name of names){
    const path=paths[name]
    const arm=section[name]??={total:{},devices:{},effects:{}}
    const v=count(path,r,firstLost,arm.devices,ids)
    const changes=effects(path,paths.original,r,index)
    assert.ok(v.points===v.hit5+v.missed+v.absent+v.wrongXY+v.wrongFloor+v.both)
    assert.ok(v.onTime===v.correct5s&&v.open===v.dropped-v.recovered)
    assert.equal(v.jumps,changes.remainingJumps+changes.newJumps)
    sum(arm.total,v)
    sum(arm.effects,changes)
  }
}
export async function part(i,fresh=false){
  const src=get((fresh?'fresh':'base')+i+'.json')
  assert.deepEqual(src.code,stamps())
  assert.deepEqual(read('batch'+i+'.json').source,pins())
  const code=fingerprint(),seen={},lookup={},groups={}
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
    if(index++%6!==i)return
    const seed=(fresh?813711:193101)+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const group=groups[key]??={}
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)}))
      replay(row,r,seed,group[kind]??={},ids)
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(index,281)
  for(const [k,b] of Object.entries(groups))for(const [kind,obj] of Object.entries(b)){
    const ref=src.groups[k][kind],before=ref.extended.total
    assert.deepEqual(obj.original.total,before)
    assert.deepEqual(obj.original.devices,ref.extended.devices)
    assert.equal(obj.all.ticks.wrongXY??0,before.wrongXY)
    assert.equal(obj.all.jumps.large??0,before.jumps)
    assert.equal(obj.recovered?.ticks.wrongXY??0,before.wrongXY-ref.turn.total.wrongXY)
    for(const name of names){
      const {total:t,effects:c}=obj[name]
      assert.equal(t.hit5,before.hit5+c.gained-c.lost)
      assert.equal(t.jumps,before.jumps+c.newJumps-c.fixedJumps)
      for(const f of ['points','runs','missed','absent','gate','gateEarly','gateWrong','early','calls','onTime','rides'])
        assert.equal(t[f],before[f])
    }
  }
  assert.deepEqual(code,fingerprint())
  return {part:i,fresh,synthetic:true,fieldVerified:false,groups,code}
}
const arg=process.argv.find(v=>v.startsWith('--display='))
if(arg){
  const i=Number(arg.split('=')[1]),fresh=process.argv.includes('--fresh')
  assert.ok(Number.isInteger(i)&&i>=0&&i<6)
  const d=await part(i,fresh)
  save((fresh?'fresh':'base')+i+'.json',d)
  console.log(i,fresh,'matched')
}
