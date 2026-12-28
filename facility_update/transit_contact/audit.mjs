import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {extended} from '../maps/pc.mjs'
import {compile} from '../transit_graph_audit/grid.mjs'
import {summary,validate} from '../transit_graph_audit/audit.mjs'
import {restore,cause} from './contact.mjs'
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const load=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const base=load('../transit_graph_audit/summary.json')
const add=(z,k,x=1)=>z[k]=(z[k]??0)+x
const unique=f=>new Set(f).size
const safe={fieldVerified:false,routeAuthorization:false,operationVerified:false,simulated:true}

export function effects(set){
  const inGate=new Map(),outGate=new Map(),gateSet=new Set(),vertical=new Set(),flights=new Set()
  for(const r of set){
    const {gate,item,before}=r
    const bins=gate.l.from.paid?outGate:inGate
    gateSet.add(gate)
    vertical.add(item)
    if(item.l.kind==='stairs')flights.add(item.l.physicalId)
    const d=bins.get(gate)??{any:0,foot:0,lift:0}
    const m=before?1:2
    d.any|=m
    d[item.l.kind==='elevator'?'lift':'foot']|=m
    bins.set(gate,d)
  }
  const both=(dict,k)=>[...dict.values()].filter(d=>d[k]===3).length
  return {accepted:set.size,stairsPair:[...set].filter(r=>r.item.l.kind==='stairs').length,
    gateTouched:gateSet.size,verticalTouched:vertical.size,stairs:flights.size,
    inAny:both(inGate,'any'),inFoot:both(inGate,'foot'),inLifts:both(inGate,'lift'),
    outAny:both(outGate,'any'),outFoot:both(outGate,'foot'),outLifts:both(outGate,'lift')}
}
export function station(g,c,reference){
  const baseline=summary(c,g)
  assert.deepEqual(baseline,reference)
  const prior=new Set(c.bridges),after=new Set(prior),before=effects(prior)
  for(const [k,n] of Object.entries(before))if(k!=='stairs')assert.equal(n,baseline[k]??0)
  const {witnesses,added,stats}=restore(g,c)
  const m={landing:0,offset:0,rise:0,originalStairs:0,certifiedStairs:0,
    landingSupported:0,landingConnected:0,otherConnected:0,additional:0,
    additionStairs:0,additionDirections:0,entry:0,exit:0,registeredEdgeUses:0,
    pairHeldHeight:0,pairHeldLevel:0,pairHeldCorridor:0,pairHeldReplay:0}
  const land=c.outcomes.filter(r=>r.reason==='landing')
  m.originalStairs=unique(land.map(r=>r.item.l.physicalId))
  m.certifiedStairs=unique(land.filter(r=>witnesses.has(r.item)).map(r=>r.item.l.physicalId))
  for(const r of land){
    add(m,'landing')
    const why=['from','to'].map(k=>cause(g,c.label,r.item.l[k]))
    add(m,why.find(t=>t!=='supported')??'coincident')
    if(witnesses.has(r.item))add(m,'landingSupported')
  }
  const byReason={}
  const updated=new Set(added.map(x=>x.r))
  for(const r of land){
    if(!witnesses.has(r.item)||updated.has(r))continue
    const steps=witnesses.get(r.item).stairs,i=r.before?steps.at(-1):steps[0]
    if(g.floor(i)!==g.floor(r.k)||c.label(i)!==c.label(r.k))add(m,'pairHeldLevel')
    else if(Math.abs(g.cells[4*i+2]-g.cells[4*r.k+2])>300)add(m,'pairHeldHeight')
    else add(m,'pairHeldCorridor')
  }
  for(const {r,w,path} of added){
    assert.ok(!after.has(r)&&c.outcomes.includes(r))
    assert.equal(r.item.l.kind,'stairs')
    assert.ok(path.length>1&&witnesses.get(r.item)===w)
    after.add(r)
    add(m,'additional')
    add(m,r.reason==='landing'?'landingConnected':'otherConnected')
    add(m,r.gate.l.from.paid?'exit':'entry')
    add(byReason,r.reason)
    for(let i=1;i<w.stairs.length;i++)if(Math.abs(g.cells[w.stairs[i]*4+2]-g.cells[w.stairs[i-1]*4+2])>285)
      add(m,'registeredEdgeUses')
  }
  m.additionStairs=unique(added.map(x=>x.r.item.l.physicalId))
  m.additionDirections=unique(added.map(x=>x.r.item))
  assert.equal(m.landing,baseline.landing??0)
  assert.equal(m.landingSupported,m.landingConnected+m.pairHeldHeight+m.pairHeldLevel+m.pairHeldCorridor)
  assert.equal(m.additional,m.landingConnected+m.otherConnected)
  assert.equal(m.additional,m.entry+m.exit)
  assert.ok([...prior].every(r=>after.has(r)))
  return {before,after:effects(after),m,restoredByOriginalReason:byReason,certificates:stats}
}
const rollup=rows=>{
  const stats={stations:0,withAnyGain:0}
  for(const row of Object.values(rows)){
    add(stats,'stations')
    if(row.m.additional) add(stats,'withAnyGain')
    for(const [k,values] of Object.entries(row))for(const [name,n] of Object.entries(values)){
      assert.ok(Number.isSafeInteger(n)&&n>=0)
      add(stats[k]??={},name,n)
      if(n>0)add((stats.n??={})[k]??={},name)
    }
  }
  return stats
}
export function verify(report){
  validate(base)
  assert.deepEqual(Object.keys(report.stations).sort(),Object.keys(base.stations).sort())
  assert.deepEqual(rollup(report.stations),report.totals)
  const before=base.stats.all.totals
  for(const [id,z] of Object.entries(report.stations)){
    const b=base.stations[id].z
    assert.equal(z.before.accepted,b.accepted)
    assert.equal(z.after.accepted,z.before.accepted+z.m.additional)
    assert.equal(z.m.landing,b.landing??0)
    assert.equal(z.m.additional,z.m.entry+z.m.exit)
    assert.equal(z.m.additional,z.m.landingConnected+z.m.otherConnected)
    assert.ok(z.m.landingConnected<=z.m.landingSupported&&z.m.landingSupported<=z.m.landing)
    for(const [k,n] of Object.entries(z.before))assert.ok(n<=z.after[k])
    assert.equal(z.before.inLifts,z.after.inLifts)
    assert.equal(z.before.outLifts,z.after.outLifts)
  }
  for(const [k,v] of Object.entries(safe))assert.equal(report[k],v)
  const s=report.totals
  assert.equal(s.before.accepted,before.accepted)
  assert.equal(s.m.landing,before.landing)
  assert.equal(s.after.accepted-s.before.accepted,s.m.additional)
  return true
}
if(process.argv.includes('--scan')){
  const rows={}
  for await(const _ of extended(root,null,(app,g,row)=>{
    assert.ok(row.scene&&row.pinned)
    assert.ok(!rows[row.station])
    const c=compile(app,g,row)
    const z=station(g,c,base.stations[row.station].z)
    rows[row.station]=z
    const n=Object.keys(rows).length
    if(n%20===0)console.log(n)
    if(z.m.landing||z.m.additional)console.log(row.station,JSON.stringify(z.m))
  })){}
  const report={...safe,totals:rollup(rows),stations:rows}
  verify(report)
  const dest=new URL('summary.json',import.meta.url)
  if(existsSync(dest))assert.deepEqual(load('summary.json'),report)
  else{
    const payload=JSON.stringify(report,null,2)+'\n'
    assert.ok(Buffer.byteLength(payload)<500000)
    writeFileSync(dest,payload,{flag:'wx'})
  }
  console.log(JSON.stringify(report.totals))
}
