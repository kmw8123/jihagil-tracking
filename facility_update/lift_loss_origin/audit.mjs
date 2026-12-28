import assert from 'node:assert/strict'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {count,read,pins,sum} from '../direction_audit/run.mjs'
import {explain} from '../lift_bottleneck/audit.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {choices,lengths,travel,approach,disembark} from '../corridor_graph/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {turn,corners,offer} from '../corridor_turn/model.mjs'
import {distance,norm,dot,turn as cross} from '../surface.mjs'
const get=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
const bump=(obj,k,n=1)=>obj[k]=(obj[k]??0)+n
const hist=(obj,field,key,n=1)=>bump(obj[field]??={},key,n)
const same=(a,b)=>a.paid===b.paid&&a.floor===b.floor
export function ridesOf(row){
  return row.events.filter(e=>e.kind==='elevator').map(e=>{
    let start=e.sample-1
    while(start>0&&!row.truth[start])start--
    return {...e,start}
  })
}
// This is retrospective. The measured source/acquisition path is deliberately
// not used for shortest-path search. No gates, level changes or jumps.
export function walkTo(graph,p,link){
  if(!same(p,link.from)||p.cross||p.arrival||p.lift||(!p.node&&p.arc?.kind!=='walk'))return Infinity
  const scores=new Map(),open=new Set()
  function push(node,d){
    if(!same(node,p)||scores.has(node)&&scores.get(node)<=d)return
    scores.set(node,d)
    open.add(node)
  }
  if(p.node)push(p.node,0)
  else for(const [e,s] of choices(graph,p))push(e.b,e.len-s)
  while(open.size){
    let node
    for(const v of open)if(!node||scores.get(v)<scores.get(node))node=v
    const dist=scores.get(node)
    open.delete(node)
    for(const e of graph.next(node)){
      if(e.kind==='elevator'&&e.link.directionId===link.directionId)return dist
      if(e.kind==='walk')push(e.b,dist+e.len)
    }
  }
  return Infinity
}
const bucket=x=>!Number.isFinite(x)?'unreachable':x<=1.5?'within1_5':x<=5?'over1_5To5':'over5'
const loc=p=>p.lift?'lift':p.arrival?'arrival':p.cross?'gatePending':p.node?'node':p.arc?.kind??'none'
const minDistance=(list,target)=>Math.min(...list.filter(p=>same(p,target)).map(p=>distance(p.point,target.point)))
export function approachRecord(graph,seen,samples,e){
  const {start,link}=e
  const near=minDistance(seen[start],link.from)
  const opts=seen[start].map(p=>walkTo(graph,p,link))
  const dist=Math.min(...opts)
  let moved=0,lag=Infinity
  for(let j=start;j>=Math.max(start-10,0);j--){
    if(seen[j].some(p=>Math.abs(walkTo(graph,p,link)-moved)<=1.5)){lag=start-j;break}
    moved+=norm(samples[j].delta)
  }
  return {near:bucket(near),walk:bucket(dist),topWalk:bucket(opts[0]),
    history:lag===0?'atDoor':lag<=4?'within2s':lag<=10?'over2To5s':'none',
    top:loc(seen[start][0])}
}
// Re-run the failed step independently to see which stage rejected all
// candidates. The model is unmodified and remains the source of predictions.
export function lastRejection(graph,beam,sample,h){
  const {delta,pressure}=sample,m=norm(delta),y=h.at(-1)
  if(m>1.500001||!delta.every(Number.isFinite)||!Number.isFinite(pressure)||pressure<250||pressure>1150)return 'invalidInput'
  let stage=0
  for(let p of beam){
    if(m<1e-8){
      if(!p.lift){
        assert.ok(Math.abs(y-p.point[1])>1.35)
        stage=5
      }
      continue
    }
    if(p.lift){
      p=disembark(p,h)
      if(!p)continue
    }
    stage=Math.max(stage,1)
    for(const a of [p,...approach(graph,p,h,delta,prior),...corners(graph,p,delta,prior)]){
      for(const [e,s] of choices(graph,a)){
        if(a.only&&a.only!==e||!e.axis||e.kind==='elevator')continue
        stage=Math.max(stage,2)
        const angle=Math.atan2(cross(e.axis,delta),dot(e.axis,delta))
        if(Math.abs(angle)>1.65)continue
        stage=Math.max(stage,3)
        const alt=offer(e,m,angle,prior)
        for(const obs of alt?[m,alt.length]:[m]){
          for(const d of lengths(obs,e.len-s,prior.speed_log)){
            if(a.slack&&d+a.slack>1.5)continue
            stage=Math.max(stage,4)
            const q=travel(a,e,s,d)
            if(!q)continue
            assert.ok(Math.abs(y-q.point[1])>1.35)
            stage=5
          }
        }
      }
    }
  }
  return ['liftOnly','noArc','heading','distance','travel','height'][stage]
}
function observe(input,samples){
  const t=turn(input),seen=[],events=[],path=[]
  let lost=-1,h
  for(const [i,{ms,delta,pressure}] of samples.entries()){
    const q=t.step({ms,delta,pressure})
    if(lost<0&&!t.beam.length){lost=i;h=t.h.slice()}
    if(q.event?.kind==='elevator')events.push({at:i,id:q.event.directionId})
    path.push(q)
    // turn() builds new states every step. Previous states are read-only.
    seen.push(t.beam)
  }
  return {seen,events,path,lost,h}
}
const phase=(r,lost,cabin,gate,sample)=>cabin?lost===cabin.sample?'landing':'cabin':
  lost===gate?'gate':!r.truth[lost]?'unknown':norm(sample.delta)<1e-8?'still':'walk'
function diagnose(row,samples,replay,id){
  const {lost,path,seen,h}=replay
  if(lost<0)return null
  assert.ok(lost>0)
  const rides=ridesOf(row)
  const first=rides.find(e=>e.start<lost&&lost<=e.sample)
  const later=rides.filter(e=>e.start>=lost)
  const gate=row.events.find(e=>e.kind==='gate').sample
  const where=phase(row,lost,first,gate,samples[lost])
  const direct=lastRejection(row.graph,seen[lost-1],samples[lost],h)
  const top=seen[lost-1][0]
  const prev=path[lost-1]
  const entry=first?approachRecord(row.graph,seen,samples,first):null
  const ref=row.truth[lost-1]
  const delay=first?(lost-first.start)*.5:null
  const err=Math.abs(h.at(-1)-top.point[1])
  const switchAt=first?first.start:lost-1
  const displayed=path[switchAt],anchor=row.truth[switchAt]
  const around=lost>1&&norm(samples[lost-1].delta)>0&&norm(samples[lost].delta)>0?
    Math.abs(Math.atan2(cross(samples[lost-1].delta,samples[lost].delta),dot(samples[lost-1].delta,samples[lost].delta))):0
  return {where,direct,entry,gate:lost<gate?'before':lost===gate?'at':'after',
    code:first?id.get(first.link.directionId).code:'none',later:later.length,
    stage:loc(top),previous:prev.pending?'pending':!ref?'absent':!same(prev,ref)?'zoneOrFloor':bucket(distance(prev.point,ref.point)),
    lastFlat:displayed.pending?'pending':!anchor?'absent':!same(displayed,anchor)?'zoneOrFloor':bucket(distance(displayed.point,anchor.point)),
    width:seen[lost-1].length,afterEntry:delay,verticalGap:err,headingChange:around*180/Math.PI,
    sameTop:anchor&&same(seen[switchAt][0],anchor)?bucket(distance(anchor.point,seen[switchAt][0].point)):'zoneOrFloor',
    sameBest:anchor?bucket(minDistance(seen[switchAt],anchor)):'absent',
    elapsed:lost*.5,firstLead:later.length?(later[0].start-lost)*.5:null,lead:later.map(e=>(e.start-lost)*.5),
    thenMissed:row.truth.slice(lost).filter(Boolean).length,thenAbsent:row.truth.slice(lost).filter(x=>!x).length}
}
function summarize(rows){
  const out={runs:rows.length,later:0,thenMissed:0,thenAbsent:0}
  for(const q of rows){
    sum(out,{later:q.later,thenMissed:q.thenMissed,thenAbsent:q.thenAbsent})
    for(const k of ['where','direct','gate','stage','previous','lastFlat','sameTop','sameBest','later']){
      hist(out,k+'Runs',q[k])
    }
    hist(out,'reason',q.where+'_'+q.direct)
    hist(out,'condition',q.mode)
    hist(out,'station',q.site)
    hist(out,'followUpByStation',q.site,q.later)
    hist(out,'followUpByMode',q.mode,q.later)
    hist(out,'followUpByOrigin',q.where,q.later)
    if(q.entry){
      for(const k of Object.keys(q.entry)){
        hist(out,'entry'+k,q.entry[k])
        hist(out,'followUp'+k,q.entry[k],q.later)
      }
      hist(out,'entryOrigin',q.site+'_'+q.code)
      hist(out,'followUpOrigin',q.site+'_'+q.code,q.later)
      hist(out,'entryCross',q.entry.near+'_'+q.entry.walk)
    }
  }
  for(const k of ['width','afterEntry','verticalGap','elapsed','firstLead','lead','headingChange']){
    const v=rows.flatMap(q=>q[k]).filter(Number.isFinite).sort((a,b)=>a-b)
    const at=p=>+v[Math.floor(p*(v.length-1))].toFixed(3)
    if(v.length)out[k]={n:v.length,min:at(0),p10:at(.1),p50:at(.5),p90:at(.9),max:at(1)}
  }
  return out
}
export function report(rows){
  const picked=rows.filter(q=>q.later)
  const overlap=new Set(picked.map(q=>q.site+'_'+q.seq))
  const unique=new Set(rows.map(q=>q.site+'_'+q.seq))
  const groups={all:rows,before:picked,liftBefore:picked.filter(q=>q.entry),flatBefore:picked.filter(q=>!q.entry),
    lift:rows.filter(q=>q.entry),flat:rows.filter(q=>!q.entry)}
  const summary=Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,summarize(v)]))
  return {uniqueRoutes:unique.size,uniqueBefore:overlap.size,pairedBefore:picked.length-overlap.size,...summary}
}
export async function audit(){
  const registry=read('../parallel_motion/inventory.json')
  const expected=read('summary.json'),bottleneck=get('../lift_bottleneck/summary.json')
  const all={},check={},seen={},ordered={},rows=[],source=pins()
  for(let i=0;i<6;i++)assert.deepEqual(read('batch'+i+'.json').source,source)
  let n=0
  const sessions=await visitCore(row=>{
    const {map,mode,origin,observations,graph}=row
    if(mode!=='elevator')return
    const key=map.key+'_elevator',id=ordered[key]??=new Map()
    const known=seen[key]??=new Set(),token=JSON.stringify([origin,observations])
    if(known.has(token))return
    const seq=known.size
    known.add(token)
    for(const e of row.events){
      if(e.link&&!id.has(e.link.directionId))id.set(e.link.directionId,{code:'v'+id.size,first:seq,
        way:e.link.to.point[1]>e.link.from.point[1]?'up':'down'})
    }
    const dirCodes=new Map(Array.from(id,([k,v])=>[k,v.code]))
    const seed=193101+seq+1000+(map.key==='ddp'?2000:0)
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const samples=perturb(r.observations,seed)
      const output=observe({origin,graph,prior},samples)
      const {path,lost,events}=output
      const section=all[key]??={centre:{},side:{}}
      sum(section[kind],count(path,r,lost,{},id))
      const local={}
      const slim=output.seen.map(states=>states.map(p=>({id:p.lift?.e.link.directionId,point:p.point,paid:p.paid,floor:p.floor})))
      explain({seen:slim,lost,events},r,local,dirCodes)
      for(const [code,n] of Object.entries(local)){
        const table=check[key+'_'+code]??={centre:{},side:{}}
        sum(table[kind],n)
      }
      const q=diagnose(r,samples,output,id)
      if(q)rows.push({...q,site:map.key,mode:kind,seq})
    }
    if(++n%20===0)console.log(n,'routes',rows.length,'first losses',rows.filter(q=>q.later).length,'before next',
      rows.reduce((s,q)=>s+q.later,0),'later lifts',rows.filter(q=>q.entry).length,'inside lifts')
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.deepEqual(source,pins())
  assert.deepEqual(sessions,registry.summary)
  assert.equal(n,188)
  assert.deepEqual(check,bottleneck.devices)
  for(const [key,s] of Object.entries(all))for(const kind of ['centre','side']){
    assert.deepEqual(s[kind],expected.groups[key][kind].after)
    const subset=rows.filter(r=>r.site+'_elevator'===key&&r.mode===kind)
    assert.equal(subset.length,s[kind].dead)
    assert.equal(subset.reduce((n,r)=>n+r.later,0),s[kind].priorLoss)
  }
  const out=report(rows)
  assert.equal(out.all.runs,115)
  assert.equal(out.before.later,130)
  return {synthetic:true,fieldVerified:false,matched:{routes:n,directions:Object.keys(check).length},...out}
}
if(process.argv.includes('--trace-first-loss')){
  const target=new URL('summary.json',import.meta.url),r=await audit()
  if(existsSync(target))assert.deepEqual(get('summary.json'),r)
  else writeFileSync(target,JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  console.log('Verified',r.before.runs,r.before.later,r.before.reason,r.flat.reason,r.lift.entrywalk)
}
