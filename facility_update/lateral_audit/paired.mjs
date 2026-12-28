// Same rows and seeds as offset.mjs. No change to model, graph or scoring.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {parallel,avoid,reject} from '../approach_graph/offset.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {grade} from '../terrain/measure.mjs'
import {distance,vector,dot} from '../surface.mjs'
const source=new URL('../approach_graph/offset.json',import.meta.url)
const baseline=JSON.parse(readFileSync(source))
const bucket=()=>({pairs:0,truth:0,missingTruth:0,center5:0,lateral5:0,center3:0,lateral3:0,
  lost:0,gained:0,bothFailed:0,bothHit:0,lostClasses:{},failedClasses:{},lostByOffset:{},truthByOffset:{},
  centerDead:0,lateralDead:0,lateralWorse:0,lateralBetter:0,gateEarlyCenter:0,gateEarlySide:0})
const report={synthetic:true,fieldVerified:false,total:bucket(),groups:{},signs:{},falseEntries:[]}
const seen={},banks=new Set(),approaches=new Set(),origins=new Set(),directions=new Set()
const falseBanks=new Set(),falseWalks=new Set(),falsePrefixes=new Set()
const bump=(o,k)=>o[k]=(o[k]??0)+1
const classify=(p,t)=>p.pending||!p.point?.every(Number.isFinite)||p.floor==null?'pending':
  p.floor!==t.floor?'floor':distance(p.point,t.point)>5?'horizontal':'ok'
const run=(r,data,seed)=>stream({origin:r.origin,graph:r.graph,prior},seed?perturb(data,seed):data,withStairs)
const asText=JSON.stringify
const same=(a,b)=>assert.ok(asText(a)===asText(b))
const walk=(row,key,seq,ref)=>{
  const {truth,events,observations}=row,{seed,q}=ref
  const sign=seed%2===0?1:-1
  const other=parallel(row,sign)
  assert.equal(other.changed,ref.changed)
  const base=run(row,observations,seed),side=run(row,other.observations,seed)
  const c=grade(row,base.path),s=grade(other,side.path)
  for(const k of ['hit5','hit3','missed','wrongXY','wrongFloor','both','gateEarly','end5'])assert.equal(s[k],q[k],k)
  const bins=[report.total,report.groups[key]??=bucket(),report.signs[sign]??=bucket()]
  for(const g of bins){
    g.pairs++;g.center5+=c.hit5;g.lateral5+=s.hit5;g.center3+=c.hit3;g.lateral3+=s.hit3
    g.centerDead+=+(base.firstLost>=0);g.lateralDead+=+(side.firstLost>=0)
    g.lateralWorse+=+(c.hit5>s.hit5);g.lateralBetter+=+(c.hit5<s.hit5)
    g.gateEarlyCenter+=c.gateEarly;g.gateEarlySide+=s.gateEarly
  }
  for(const [i,t] of truth.entries()){
    const b=other.truth[i]
    if(!t){assert.ok(!b);for(const g of bins)g.missingTruth++;continue}
    const d=distance(t.point,b.point),zone=d>.5?'beyond50cm':d>1e-7?'near':'same'
    const x=classify(base.path[i],t),y=classify(side.path[i],b)
    for(const g of bins){
      g.truth++;bump(g.truthByOffset,zone)
      if(y!=='ok')bump(g.failedClasses,y)
      if(x==='ok'&&y!=='ok'){
        g.lost++;bump(g.lostClasses,y);bump(g.lostByOffset,zone)
      }else if(x!=='ok'&&y==='ok')g.gained++
      else if(y==='ok')g.bothHit++
      else g.bothFailed++
    }
  }
  const gate=events.find(e=>e.kind==='gate')
  for(const n of baseline.negative.filter(x=>x.key===key&&x.seq===seq&&x.seed===seed&&x.falseGate)){
    const test=avoid(row,n.kind)
    const {path}=run(row,test.data,seed)
    same(path.slice(0,test.n),base.path.slice(0,test.n))
    const result=reject(test,path)
    for(const k of Object.keys(result))assert.equal(result[k],n[k])
    const j=path.findIndex(x=>x.event?.kind==='gate')
    const real=base.path.findIndex(x=>x.event?.kind==='gate')
    const l=path[j].event
    const line=row.map.links.find(l=>l.kind==='gate'&&!l.from.paid&&l.bankIndex===gate.bankIndex)
    falseWalks.add(asText([key,seq,seed]))
    falseBanks.add(asText([key,l.bankIndex]))
    falsePrefixes.add(asText([key,test.data.slice(0,j+1)]))
    const before=j<test.n
    report.falseEntries.push({group:key,type:n.kind,atSameBank:l.bankIndex===gate.bankIndex,
      commonPrefix:before,sameCall:j===real,
      leadToPositiveCrossingSec:(gate.sample-j)*.5,
      leadToFirstChangedSampleSec:(test.n-j)*.5,
      positiveLeadSec:(gate.sample-real)*.5,
      beforePlaneM:before?+(-dot(vector(line.center,truth[j].point),line.from.axis)).toFixed(3):null})
  }
}
await visitCore(row=>{
  const {origin,map,mode,observations,events}=row,key=map.key+'_'+mode
  const set=seen[key]??=new Set()
  const id=asText([origin,observations])
  if(set.has(id))return
  const seq=set.size;set.add(id)
  if(seq<4)return
  const gate=events.find(q=>q.kind==='gate')
  banks.add(asText([map.key,gate.bankIndex]))
  origins.add(asText([map.key,origin]))
  directions.add(asText([map.key,events.map(e=>e.link?.directionId??e.bankIndex)]))
  approaches.add(asText([map.key,origin,observations.slice(0,gate.sample+1)]))
  const refs=baseline.reports.filter(r=>r.key===key&&r.seq===seq)
  assert.equal(refs.length,2)
  for(const r of refs)walk(row,key,seq,r)
  console.error('paired',report.total.pairs)
},{limit:8,compileStation:fullMap,allow:k=>k!=='gangnam'})
assert.equal(report.total.pairs,baseline.reports.length)
assert.equal(report.falseEntries.length,baseline.negative.filter(n=>n.falseGate).length)
for(const g of [report.total,...Object.values(report.groups),...Object.values(report.signs)]){
  assert.equal(g.center5,g.lost+g.bothHit)
  assert.equal(g.lateral5,g.gained+g.bothHit)
  assert.equal(g.truth,g.bothFailed+g.gained+g.lost+g.bothHit)
}
report.unique={pairs:report.total.pairs,centerWalks:report.total.pairs/2,
  origins:origins.size,gates:banks.size,facilitySequences:directions.size,approaches:approaches.size,
  falseSequences:falseWalks.size,falseBanks:falseBanks.size,falsePrefixes:falsePrefixes.size}
report.negative={inSource:baseline.negative.length,unsupported:baseline.negative.filter(n=>n.unsupported).length,
  reevaluated:report.falseEntries.length}
writeFileSync(new URL('summary.json',import.meta.url),asText(report,null,2)+'\n')
console.log(asText([report.total,report.unique,report.falseEntries,report.negative]))
