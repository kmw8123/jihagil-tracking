// Synthetic positions on the current PC station catalog, with real or synthetic alarms.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {source} from '../station_system/source.mjs'
import {primary,extended} from '../station_system/inventory.mjs'
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs'
import {LiftSession} from '../lift_link/bridge.mjs'
import {catalog} from '../lift_link/catalog.mjs'
import {MapLift} from './adapter.mjs'

const model=JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url)))
const direction=link=>Math.sign(link.to.point[1]-link.from.point[1])
const pose=l=>[l.point[0],l.point[2],levelCode(l.floor)]
const observed={update(ms,batch){return batch.events}}
const measured={update(ms,{events}){
  const v=events.find(q=>q.height!==null)
  return {ms,direction:v?.direction??0,deltaHeight:v?.height??null}
}}

function walk(links,link,row,before=false,caseName='normal'){
  const world=link.begin()
  const adapter=before?new LiftSession(links,measured):new MapLift(links,observed)
  const display=new MapDisplay(model,world,0,adapter)
  const batches=new Map()
  for(const [i,d,h] of row.events){
    if(!batches.has(i))batches.set(i,[])
    batches.get(i).push({direction:d,height:h})
  }
  const arrival=row.direction===0?Infinity:Math.max(2,row.ticks-4)
  let changed=0,correct=0,transitionTick=-1
  for(let tick=0;tick<row.ticks;tick++){
    const ms=tick*500
    const p=tick>=arrival?link.to:link.from
    const fix=caseName==='noFix'?null:{
      source:'external-position',ms:caseName==='stale'?ms-500:ms,position:pose(p)}
    const sensors={events:batches.get(tick)??[],independent:fix}
    const state=display.step({station:link.id,ms,sensorMs:ms,base:pose(p),delta:[0,0],
       reference:levelCode(p.floor),grid:tick%2?null:{tick,candidates:[]},sensors})
    assert.equal(state.fieldVerified,false)
    if(!state.transition)continue
    changed++
    if(state.transition==='elevator'&&state.floor===link.to.floor&&state.paid===link.paid&&
       state.status==='mapped'&&gap(state.point,link.to.point)<=.3&&tick>=arrival){
       correct++
       transitionTick=tick
    }
  }
  if(!changed)return 'held'
  if(changed>1||correct!==1)return 'wrong'
  assert(transitionTick>=arrival+1)
  return 'arrived'
}

function control(links,l,name){
  const d=direction(l)
  const sign=name==='opposite'?-d:d
  const counts={expired:16,two:4}
  const events=name==='absent'?[]:[[1,sign,name==='pressure'?2*sign:null]]
  const outcome=walk(links,l,{ticks:counts[name]??6,direction:d,events},false,name)
  if(name==='pressure'||name==='inertial')return Number(outcome==='arrived')
  assert.equal(outcome,'held',name)
  return 1
}

const counts=()=>({n:0,arrived:0,held:0,wrong:0})
const paired=()=>({pressure:counts(),combined:counts(),recovered:0,lost:0,noMotion:0,noMatch:0,timingOrGeometry:0})
function compare(out,links,l,row){
  const a=walk(links,l,row,true)
  const b=walk(links,l,row,false)
  out.pressure.n++
  out.combined.n++
  out.pressure[a]++
  out.combined[b]++
  out.recovered+=Number(a==='held'&&b==='arrived')
  out.lost+=Number(a==='arrived'&&b==='held')
  if(b==='held'&&row.direction){
    if(!row.events.length)out.noMotion++
    else if(!row.events.some(v=>v[1]===row.direction))out.noMatch++
    else out.timingOrGeometry++
  }
  return b
}

const packets=JSON.parse(readFileSync(0,'utf8'))
const pools=Object.fromEntries([-1,1,0].map(d=>[d,packets.activities.filter(v=>v.direction===d)]))
assert.equal(pools[0].length,818)
assert.equal(pools[1].length+pools[-1].length,125)
const idx={'-1':0,'1':0,'0':0}
const all={up:paired(),down:paired(),stationary:paired(),catalog:paired()}
const app=await source(process.argv[2])
const stats={}
const controls=['absent','opposite','noFix','two','expired','stale']
try{
 for(const st of app.locations){
  const ctx=st.key.startsWith('l1-')?await extended(app,st):primary(app,st)
  const {links,records,issues,dispose}=await catalog(app,st,ctx)
  const s=stats[st.id]={map:ctx.row.digest,records,links:links.length,issues,unavailable:0,
        pressure:0,inertial:0,blocked:0,up:0,down:0,mixedArrived:0,mixedHeld:0,mixedWrong:0}
  try{
   for(const link of links){
    const unit=link.begin()
    if(!unit||unit.floor!==link.from.floor||unit.paid!==link.paid||!link.approachable(unit)){
      s.unavailable++
      continue
    }
    for(const key of ['pressure','inertial'])s[key]+=control(links,link,key)
    for(const name of controls)s.blocked+=control(links,link,name)
    const d=direction(link)
    const key=d>0?'up':'down'
    s[key]++
    const pool=pools[d]
    const row=pool[idx[d]%pool.length]
    const mixed=compare(all.catalog,links,link,row)
    if(mixed==='arrived')s.mixedArrived++
    else if(mixed==='held')s.mixedHeld++
    else s.mixedWrong++
    if(idx[d]<pool.length)compare(all[key],links,link,row)
    idx[d]++
    for(let reps=0;reps<2&&idx[0]<pools[0].length;reps++){
      compare(all.stationary,links,link,pools[0][idx[0]++])
    }
   }
  }finally{dispose()}
 }
}finally{await app.close()}
for(const d of [-1,1,0])assert(idx[d]>=pools[d].length,'Insufficient catalog for balanced replay')
const total={stations:Object.keys(stats).length,covered:0}
for(const s of Object.values(stats)){
 if(s.links)total.covered++
 for(const [k,v] of Object.entries(s))if(Number.isInteger(v))total[k]=(total[k]??0)+v
}
console.log(JSON.stringify({total,controls,stats,all}))
