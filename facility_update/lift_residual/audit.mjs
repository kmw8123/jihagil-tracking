import assert from 'node:assert/strict'
import {writeFileSync,existsSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {read,sum,pins} from '../direction_audit/run.mjs'
import {measure,get,stamps} from '../lift_history/run.mjs'
import {simultaneous,restore} from '../lift_history/model.mjs'
import {support,choose} from '../lift_reserve/model.mjs'
import {ridesOf,walkTo} from '../lift_loss_origin/audit.mjs'
import {norm} from '../surface.mjs'

const vector=rows=>rows.reduce(([x,y],v)=>[x+v[0],y+v[1]],[0,0])
const bucket=r=>!Number.isFinite(r)?'none':r<=1.5?'near':r<=5?'medium':r<=10?'far':'over10'
const weight=r=>r>=.8?'sufficient':r>=.5?'half':r>=.1?'tenth':r>0?'tiny':'none'
const isTarget=(a,id)=>a?.e.link.directionId===id
const hist=(data,k,v,n=1)=>{const b=data[k]??={};b[v]=(b[v]??0)+n}
const hit=(g,id)=>g.list.some(a=>isTarget(a,id))

// This recorder knows only observations, the same static graph and the origin.
// State arrays are replaced on each step of the original filter, not mutated.
export function run(input,samples){
  const t=simultaneous(input,['turn','extended']),c=t.cases[1]
  const states=t.cases.map(b=>({attempts:b.attempts,path:[],empty:[]}))
  const stops=new Map()
  for(const [i,{ms,delta,pressure}] of samples.entries()){
    const still=norm(delta)<1e-8
    const before=still&&!c.stop&&c.recent.length?{
      beam:c.t.beam,initial:c.t.h.at(-1),heading:vector(c.recent),past:c.past.slice()}:null
    const q=t.step({ms,delta:delta.slice(),pressure})
    if(before&&c.stop)stops.set(i-1,{...before,stop:c.stop})
    for(const [j,s] of states.entries()){
      s.path.push(q[j])
      s.empty.push(!t.cases[j].t.beam.length)
    }
  }
  return {plain:states[0],extended:states[1],stops}
}

const levels=['empty','floor','fare','pending','initialHeight','negligible','unreachable',
  'distance','heading','historyBend','historyDistance','pressure','conflict','mass','exit','offered']
const rank=s=>levels.indexOf(s)
const best=rows=>rows.slice().sort((a,b)=>rank(b.stage)-rank(a.stage))[0]
export function decision(group,heights,delta,graph,id){
  const pass=choose(group,heights,delta,graph)
  // Equal weighting isn't part of the estimator. Here it distinguishes the
  // pressure trajectory check from mass and exit-direction checks.
  const candidates=[]
  for(const item of group.list){
    const unit={list:[item],total:Math.exp(-item.p.cost)}
    const walk={next:n=>[{kind:'walk',len:1,a:n,b:n,axis:[1,0]}]}
    if(choose(unit,heights,[1,0],walk))candidates.push(item)
  }
  const target=candidates.filter(a=>isTarget(a,id))
  if(!target.length)return {stage:'pressure',strength:'none'}
  const keys=new Set(candidates.map(a=>JSON.stringify([a.p.key,a.e.link.directionId])))
  const mass=target.reduce((v,a)=>v+Math.exp(-a.p.cost),0)
  const strength=weight(mass/group.total)
  const stage=keys.size!==1?'conflict':mass<group.total*.8?'mass':!pass?'exit':'offered'
  assert.equal(isTarget(pass,id),stage==='offered')
  return {stage,strength}
}

export function inspectWindow(graph,link,beam,h,heading,k,distance,heights,delta){
  const id=link.directionId
  let list=beam
  const blocked=stage=>({stage,k,strength:'none',length:'none'})
  if(!list.length)return blocked('empty')
  list=list.filter(p=>p.floor===link.from.floor)
  if(!list.length)return blocked('floor')
  list=list.filter(p=>p.paid===link.from.paid)
  if(!list.length)return blocked('fare')
  list=list.filter(p=>!p.cross&&!p.arrival&&!p.lift&&!p.queue.length&&(p.node||p.arc?.kind==='walk'))
  if(!list.length)return blocked('pending')
  list=list.filter(p=>Math.abs(h-p.point[1])<=.35)
  if(!list.length)return blocked('initialHeight')
  list=list.filter(p=>Math.exp(-p.cost)>=1e-6)
  if(!list.length)return blocked('negligible')
  const group=support(graph,beam,heading,k===0,h)
  const d=list.map(p=>walkTo(graph,p,link)),length=bucket(Math.min(...d))
  if(!Number.isFinite(Math.min(...d))){
    assert.ok(!hit(group,id))
    return blocked('unreachable')
  }
  if(!hit(group,id)){
    const inside=list.some((p,i)=>d[i]<=Math.min(10,3*p.speedSD*Math.sqrt(5.4*p.since)))
    return {...blocked(inside?'heading':'distance'),length}
  }
  if(k){
    if(norm(heading)<.9*distance)return {...blocked('historyBend'),length}
    group.list=group.list.filter(a=>Math.abs(a.d-distance)<=1.5)
    if(!hit(group,id))return {...blocked('historyDistance'),length}
  }
  return {k,length,...decision(group,heights,delta,graph,id)}
}
function inspectStop(r,stop,delta,graph){
  const {link}=r,id=link.directionId
  if(!stop)return {stage:'empty',current:'empty',bestK:0,length:'none',strength:'none',retry:'none'}
  const {beam,initial,heading,past,stop:s}=stop
  const current=inspectWindow(graph,link,beam,initial,heading,0,0,s.heights,delta)
  const windows=[current]
  assert.equal(isTarget(choose(s,s.heights,delta,graph),id),current.stage==='offered')
  for(let k=1;k<=past.length;k++){
    const tail=past.slice(-k),q=tail[0],v=tail.map(t=>t.delta)
    const row=inspectWindow(graph,link,q.beam,q.h,vector(v),k,v.reduce((n,d)=>n+norm(d),0),s.heights,delta)
    const old=s.old.find(g=>g.k===k)
    assert.equal(Boolean(old&&isTarget(choose(old,s.heights,delta,graph),id)),row.stage==='offered')
    windows.push(row)
  }
  const m=best(windows)
  const idPick=restore(s,delta,graph)
  const stage=m.stage==='offered'&&!isTarget(idPick,id)?'historyConflict':m.stage
  assert.equal(isTarget(idPick,id),stage==='offered')
  const retry=windows.slice(1).length?best(windows.slice(1)).stage:'none'
  return {stage,current:current.stage,bestK:m.k,length:current.length,strength:m.strength,retry}
}
function timed(path,rides){
  const found=new Set()
  return rides.map(e=>{
    for(let j=e.sample;j<path.length&&j<=e.sample+10;j++){
      if(!found.has(j)&&path[j].event?.directionId===e.link.directionId){
        found.add(j);return true
      }
    }
    return false
  })
}

export function diagnose(row,samples,output,ids){
  const {extended:t,plain,stops}=output
  const rides=ridesOf(row),scored=timed(t.path,rides),original=timed(plain.path,rides)
  return rides.map((r,i)=>{
    const {start,sample,link}=r
    const stop=stops.get(start)
    const e=sample+1
    assert.ok(samples.slice(start+1,e).every(x=>norm(x.delta)<1e-8))
    const dead=t.empty[start]
    let lost=start
    while(lost>0&&t.empty[lost-1])lost--
    const age=dead?(start-lost)*.5:null
    const attempt=t.attempts.find(a=>a.ms===e*500)
    const kind=scored[i]?'hit':'miss'
    const detail={code:ids.get(link.directionId).code,way:ids.get(link.directionId).way,kind,
      plain:original[i],dead,age:age===null?'live':age<2?'within2':age<10?'within10':'over10',
      stage:attempt?'offered':'ordinary',attempt:!!attempt}
    if(scored[i]&&!attempt)return detail
    if(!(samples[e]&&norm(samples[e].delta)>=1e-8))return {...detail,stage:'noExit'}
    if(stop)assert.equal(stop.stop.heights.length,sample-start)
    if(!t.empty[sample])return {...detail,stage:'notEmpty'}
    const result=inspectStop(r,stop,samples[e].delta,row.graph)
    const id=link.directionId
    assert.equal(result.stage==='offered',!!attempt&&attempt.id===id)
    let root='direct',lag=0
    if(dead){
      const parent=rides.findIndex(a=>a.start<lost&&lost<=a.sample)
      root=parent<0?'priorWalk':'priorRide'
      lag=parent<0?0:i-parent
    }
    return {...detail,...result,root,lag}
  })
}
const summary=items=>{
  const out={n:items.length}
  for(const r of items){
    for(const k of ['stage','age','site','mode','way','root','lag','length','strength','current','retry','bestK']){
      if(r[k]!=null)hist(out,k,r[k])
    }
    if(r.stage)hist(out,'byMode',r.mode+'_'+r.stage)
    if(r.stage)hist(out,'bySite',r.site+'_'+r.stage)
    hist(out,'byOrigin',r.site+'_'+r.code)
  }
  return out
}
export function aggregate(items){
  const misses=items.filter(x=>x.kind==='miss')
  const restored=items.filter(x=>x.attempt)
  const failures=misses.filter(r=>r.stage!=='empty')
  const n=(xs,f)=>xs.filter(f).length
  const devices={}
  for(const r of items){
    const k=r.site+'_'+r.code
    const group=(devices[k]??={})[r.mode]??={}
    hist(group,'all',r.kind)
    if(r.dead)hist(group,'prior',r.kind)
    if(r.kind==='miss')hist(group,'loss',r.stage)
  }
  return {rides:items.length,ok:n(items,x=>x.kind==='hit'),prior:n(items,x=>x.dead),
    lost:n(items,x=>x.kind==='miss'&&x.plain),gained:n(items,x=>x.kind==='hit'&&!x.plain),
    priorRecovered:n(items,x=>x.dead&&x.kind==='hit'),
    noCandidates:summary(misses.filter(x=>x.stage==='empty')),missed:summary(misses),
    remaining:summary(failures),missedLive:summary(misses.filter(r=>!r.dead)),
    missedPrior:summary(misses.filter(r=>r.dead)),restored:summary(restored),devices}
}

export async function audit(prefix='base'){
  const results=get(prefix+'-summary.json'),source=pins(),code=stamps()
  const observed={},sets={},ids={},items=[]
  const registry=read('../parallel_motion/inventory.json')
  for(let i=0;i<6;i++){
    assert.deepEqual(get(prefix+i+'.json').code,code)
    assert.deepEqual(read('batch'+i+'.json').source,source)
  }
  let n=0
  const sessions=await visitCore(row=>{
    const {origin,map,mode,observations,graph}=row
    if(mode!=='elevator')return
    const key=map.key+'_elevator',id=ids[key]??=new Map()
    const paths=sets[key]??=new Set(),token=JSON.stringify([origin,observations])
    if(paths.has(token))return
    const seq=paths.size
    paths.add(token)
    for(const e of row.events){
      if(e.link&&!id.has(e.link.directionId))
        id.set(e.link.directionId,{code:'v'+id.size,first:seq,way:e.link.to.point[1]>e.link.from.point[1]?'up':'down'})
    }
    const seed=(prefix==='base'?193101:813711)+seq+1000+(map.key==='ddp'?2000:0)
    const groups=observed[key]??={}
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const samples=perturb(r.observations,seed),out=run({origin,graph,prior},samples)
      const group=groups[kind]??={total:{},devices:{},checks:{}}
      measure(out.extended,r,group,id,out.plain)
      const rows=diagnose(r,samples,out,id)
      for(const q of rows)items.push({...q,mode:kind,site:map.key})
    }
    if(++n%20===0)console.log('checked',prefix,n,'routes',items.length,'rides')
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.deepEqual(sessions,registry.summary)
  assert.equal(n,188)
  assert.deepEqual(source,pins());assert.deepEqual(stamps(),code)
  const report=aggregate(items)
  for(const [k,b] of Object.entries(observed))for(const [pos,r] of Object.entries(b)){
    const expected=results.groups[k][pos].extended
    assert.deepEqual(r.total,expected.t)
    assert.deepEqual(r.checks,expected.audit)
    for(const [slot,d] of Object.entries(r.devices)){
      const record=results.macro[pos][k+'/'+slot].extended
      const actual=report.devices[k.split('_')[0]+'_'+slot][pos]
      assert.equal(record.rides,d.total.rides)
      assert.equal(record.correct,d.total.onTime)
      assert.equal(record.correct,actual.all.hit??0)
      assert.equal(record.rides-record.correct,actual.all.miss??0)
    }
  }
  assert.equal(items.length,904)
  assert.equal(Object.keys(report.devices).length,18)
  assert.equal(report.lost,0)
  if(prefix==='base'){
    assert.equal(report.missed.n,168)
    assert.equal(report.prior,95)
    assert.equal(report.gained,58)
  }
  return {synthetic:true,fieldVerified:false,routes:n,prefix,...report}
}
if(process.argv.includes('--inspect-loss')){
  const name=process.argv.includes('--fresh')?'fresh':'base'
  const target=new URL(name+'.json',import.meta.url)
  const result=await audit(name)
  if(existsSync(target))assert.deepEqual(get('../lift_residual/'+name+'.json'),result)
  else writeFileSync(target,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log('Matched',name,result.missed.n,result.missed.stage)
}
