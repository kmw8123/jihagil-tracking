import assert from 'node:assert/strict'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {build} from './model.mjs'
import {play,modeAllowed,normalPlans,rides} from './physical.mjs'

import {cached} from './cache.mjs'
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const json=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const ledger=json('../../stepfree_audit/rows.json')
const restored=new Set(Object.entries(json('../transit_contact/summary.json').stations).filter(([,v])=>v.m.additional).map(([id])=>id))
const blocked=json('../../blocked_motion/audit.json').stations
const controls=new Set(['st-1017','st-1019','st-0158'])
const count=(z,k,n=1)=>z[k]=(z[k]??0)+n
const stats=()=>({total:0,arrived:0,strictGate:0,initial:0,enhanced:0,gain:0,rides:0,closed:0,normalLift:0})
const key=(group,k)=>group[k]??=stats()
const failure=k=>({arrived:false,reason:k})
export const agree=(a,b)=>a.length===b.length&&a.every((v,i)=>b[i]===v)
export function physicalControls(g,menu,id){
  const prior=blocked.find(x=>x.id===id)
  const origins=new Map(),starts=new Set()
  if(!prior)return {starts,attempts:0}
  for(const item of menu){
    const {boarding:b,id}=item
    const node=g.nearest(g.data.routes[id].start)
    const row=origins.get(node)??{labels:new Set(),n:0}
    row.labels.add(b.startLabel??b.exit);row.n++
    origins.set(node,row)
  }
  let attempts=0
  for(const t of prior.origins){
    const matches=[...origins].filter(([node,o])=>g.floor(node)===t.floor&&o.n===t.checks.menus&&
      agree([...o.labels].sort(),t.labels.slice().sort()))
    const exact=matches.filter(([i])=>t.sides.every(side=>{
      const [dx,dz]={'+X':[1,0],'-X':[-1,0],'+Z':[0,1],'-Z':[0,-1]}[side.direction]
      const origin=g.xyz(i)
      const w=g.walk({point:origin,i,paid:-1,arrived:false},dx,dz,.5)
      return (g.step(i,dx,dz)>=0)===side.canStep&&
        Math.round(1000*Math.hypot(w.point[0]-origin[0],w.point[2]-origin[2]))===side.directMm
    }))
    if(exact.length!==1){console.error('control-unresolved',matches.length,exact.length);continue}
    starts.add(exact[0][0]);attempts+=t.attempts.length
  }
  return {starts,attempts}
}
const rank=r=>4*Number(!rides(r))+2*Number(!!r.nativeLanding)+Number(!!r.requiresTransfer)
function reference(menu,g,id){
  if(controls.has(id))return new Set()
  const out=new Set()
  for(const mode of ['normal','elevator']){
    const a=menu.filter(t=>!t.closed&&t.boarding.mode===mode)
    const score=t=>rank(g.data.routes[t.id])
    a.sort((a,b)=>score(a)-score(b)||(a.id<b.id?-1:a.id>b.id?1:0))
    if(a.length)out.add(a[0].id)
  }
  return out
}
const abs=k=>k[0].toUpperCase()+k.slice(1)
function evaluate(q,groups){
  for(const o of groups){
    count(o,'total')
    if(q.closed){count(o,'closed');continue}
    if(!q.actual.arrived){
      count(o,q.actual.reason==='normalLift'?'normalLift':'engine'+abs(q.actual.reason))
      continue
    }
    const a=q.actual
    count(o,'arrived')
    count(o,'steps',a.steps)
    count(o,'rides',a.ride)
    count(o,'frames',a.frames)
    if(a.gateOK)count(o,'strictGate')
    if(a.transfer)count(o,'transfer')
    if(a.levelChange)count(o,'levelChange')
    if(a.ride)count(o,'liftUsed')
    for(const k of a.failure)count(o,'flag'+abs(k))
    if(q.before.arrived)count(o,'initial')
    if(q.mode==='normal'){
      const side=(r,where)=>r.arrived||r[where]
      for(const label of ['pre','post']){
        if(side(q.before,label))count(o,label+'Baseline')
        if(side(q.after,label))count(o,label+'Enhanced')
      }
    }
    if(!q.after.arrived){count(o,'held'+abs(q.after.reason));continue}
    count(o,'enhanced')
    if(!q.before.arrived)count(o,'gain')
    if(q.mode==='normal'){
      const p=q.after.pre.length,s=q.after.post.length
      const arcs=[...q.after.pre,...q.after.post]
      count(o,q.same?'unchangedPath':'otherPath')
      if(arcs.some(x=>x.l.kind==='stairs'))count(o,'hasStairs')
      if(arcs.some(x=>x.l.kind==='escalator'))count(o,'hasEscalator')
      count(o,'flights',p+s)
      count(o,p&&s?'bothSides':p?'beforeOnly':s?'afterOnly':'noFlight')
    }
  }
}
export async function visit(app,g,row,report){
  const {station:id}=row
  const ctx=build(app,g,row)
  const surface=process.argv.includes('--uncached')?g:cached(g)
  const {numberedOrigin}=await import(pathToFileURL(app.path('scripts/numbered-origin.mjs')))
  const api=await app.load('domain/physicalWalk')
  const menu=(await app.loadWalkRoutes(id)).filter(r=>r.boarding).map(t=>({...t,
    closed:app.exitClosures.some(c=>c.station===id&&c.exit===t.boarding.exit)}))
  const fixed=ledger.filter(w=>w.station===id&&w.reason==='fixed')
  const affected=ledger.some(w=>w.station===id)
  const fixedIds=new Set(fixed.flatMap(w=>w.routes??[w.route]))
  const prior=physicalControls(g,menu,id),ref=reference(menu,g,id)
  const starts=new Set(),goals=new Set()
  for(const item of menu){
    if(item.closed||item.boarding.mode!=='normal')continue
    const r=g.data.routes[item.id]
    if(!modeAllowed(r,'normal'))continue
    starts.add(g.nearest(r.start));goals.add(g.nearest(r.target))
  }
  const check=normalPlans(ctx,starts,goals)
  const local={normal:stats(),elevator:stats()},hits=new Map()
  count(report,'stations')
  count(report,'affectedStations',+affected)
  count(report,'blockedStarts',prior.starts.size)
  count(report,'blockedTries',prior.attempts)
  count(report,'rawArcs',ctx.initial.size)
  count(report,'graphArcs',ctx.expanded.size)
  for(const item of menu){
    const {id:rid,boarding:b,closed}=item,r=g.data.routes[rid],mode=b.mode
    assert.ok(r?.start&&r?.target&&!r.reason&&['normal','elevator'].includes(mode))
    const groups=[report.all,report[mode],local[mode],key(report.origin,(numberedOrigin(b)?'numbered':'other')+abs(mode)),
      key(report.service,b.service+abs(mode)),key(report.sources,row.source+abs(mode))]
    if(ref.has(rid))groups.push(report.subset)
    if(affected)groups.push(key(report.historical,'station'+abs(mode)))
    if(fixedIds.has(rid)){
      assert.ok(numberedOrigin(b)&&mode==='elevator')
      groups.push(key(report.historical,'fixedMenus'))
    }
    if(prior.starts.has(g.nearest(r.start)))groups.push(key(report.historical,'blocked'+abs(mode)))
    if(id==='st-0156')groups.push(report.sinseol[mode])
    if(mode==='normal')groups.push(key(report.priorContact,restored.has(id)?'affected':'other'))
    const q={mode,closed}
    if(!closed){
      if(!modeAllowed(r,mode))q.actual=failure('normalLift')
      else{
        const nav=new api.StationNavigator(surface,r)
        const path=nav.routeFrom(nav.begin,30000)
        q.actual=play(ctx,nav,mode,path,api)
        if(q.actual.arrived){
          if(mode==='normal'){
            q.before=check(nav,api,ctx.initial)
            q.after=q.before.arrived?q.before:check(nav,api,ctx.expanded)
            q.same=q.after.arrived&&agree(path,q.after.path)
          }else{
            const bad=q.actual.failure
            const why=bad.has('unregisteredGate')||bad.has('uncertainGate')?'gate':
              bad.has('unmatchedLift')?'lift':bad.has('conditional')?'transfer':
              bad.has('liftWalkLevel')?'level':bad.has('liftWalkBand')?'band':bad.has('liftWalkFare')?'fare':'surface'
            q.before=q.after=bad.size?failure(why):{arrived:true}
          }
        }
      }
    }
    if(fixedIds.has(rid))hits.set(rid,{arrived:q.actual?.arrived,full:q.after?.arrived})
    evaluate(q,groups)
  }
  for(const w of fixed){
    const targets=(w.routes??[w.route]).map(rid=>hits.get(rid))
    assert.ok(targets.every(Boolean))
    count(report,'fixed')
    if(targets.every(t=>t.arrived))count(report,'fixedReplay')
    if(targets.every(t=>t.full))count(report,'fixedGraph')
  }
  for(const [mode,z] of Object.entries(local)){
    const k=key(report.stationCounts,mode)
    for(const [name,v] of Object.entries(z))if(v)count(k,name)
  }
  if(local.normal.enhanced+local.elevator.enhanced)count(report,'graphStations')
  if(local.normal.enhanced&&local.elevator.enhanced)count(report,'bothModes')
  if(local.normal.gain)count(report,'gainStations')
}
export function init(){
  return {scope:'pc-physical-menu',simulated:true,fieldVerified:false,authorization:false,
    all:stats(),normal:stats(),elevator:stats(),sinseol:{normal:stats(),elevator:stats()},
    subset:stats(),service:{},origin:{},sources:{},historical:{},priorContact:{},stationCounts:{}}
}
export function verify(s){
  assert.equal(s.stations,102)
  assert.equal(s.all.total,3658)
  assert.equal(s.normal.total,1987)
  assert.equal(s.elevator.total,1671)
  assert.equal(s.all.closed,12)
  assert.equal(s.normal.rides+s.all.normalLift,0)
  assert.equal(s.fixed,27)
  const old=blocked.flatMap(b=>b.origins)
  assert.equal(old.length,9)
  assert.equal(old.reduce((a,b)=>a+b.attempts.length,0),11)
  assert.equal(old.reduce((a,b)=>a+b.checks.menus,0),67)
  assert.ok(s.blockedStarts<=9&&s.blockedTries<=11)
  assert.ok(s.historical.blockedNormal.total+s.historical.blockedElevator.total<=67)
  assert.equal(s.affectedStations,27)
  assert.equal(s.subset.total,194)
  assert.equal(s.subset.strictGate,193)
  assert.equal(s.subset.rides,174)
  for(const k of ['all','normal','elevator']){
    const z=s[k]
    assert.ok(z.arrived+z.closed<=z.total)
    assert.equal(z.initial+z.gain,z.enhanced)
    assert.equal(z.enhanced+Object.entries(z).reduce((n,[k,x])=>n+(k.startsWith('held')?x:0),0),z.arrived)
  }
  return true
}
if(process.argv.includes('--scan')){
  const s=init()
  const id=process.argv.find(s=>s.startsWith('st-'))
  const part=process.argv.includes('--even')?0:process.argv.includes('--odd')?1:null
  let i=0
  for await(const _ of extended(root,id??null,async(app,g,row)=>{
    if(part!==null&&(i++)%2!==part)return
    await visit(app,g,row,s)
    if(s.stations%5===0)console.log(s.stations,s.all.arrived,s.all.enhanced)
  })){}
  if(!id){
    if(part===null)verify(s)
    const name=part===null?'summary.json':'part'+part+'.json'
    const dest=new URL(name,import.meta.url)
    if(existsSync(dest))assert.deepEqual(json(name),s)
    else writeFileSync(dest,JSON.stringify(s,null,2)+'\n',{flag:'wx'})
  }
  console.log(JSON.stringify([s.normal,s.elevator,s.historical,s.sinseol]))
}
