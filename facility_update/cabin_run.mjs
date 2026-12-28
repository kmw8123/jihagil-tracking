import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {home,read,sum,sha} from './prepare.mjs'
import {stations} from './stations.mjs'
import {strictPC,strictMobile} from './strict_probe.mjs'
import {extended} from './maps/pc.mjs'
import {chains} from './chain_scenes.mjs'
import {inject} from './challenge.mjs'
import {History} from './history.mjs'
import {distance} from './surface.mjs'
const noise=JSON.parse(execFileSync('python',['-B','-m','facility_update.noise'],{encoding:'utf8',cwd:home('../')}))
const prior=read('calibration.json').prior
const bank=l=>l.bankId??l.physicalId
const same=(a,b)=>a.kind===b.kind&&bank(a)===bank(b)&&a.from.floor===b.from.floor&&
 a.to.floor===b.to.floor&&a.from.paid===b.from.paid&&a.to.paid===b.to.paid
const keys=['cabin','long','shortGap','dev0','dev1']
const priorReports=['history-pc.json','history-mobile.json']
const previous=priorReports.map(read)
for(const r of previous){
  assert.equal(sha(JSON.stringify(noise)),r.residuals)
  for(const [f,h] of Object.entries(r.source))assert.equal(sum(f),h)
}
import {Cabin} from './cabin.mjs'
import {norm} from './surface.mjs'
const files=[...priorReports,'CABIN.md','cabin.mjs','cabin_run.mjs','posthoc.json']
const pins=()=>Object.fromEntries(files.map(f=>[f,sum(f)]))
const report={source:pins(),synthetic:true,fieldVerified:false,development:true,byStation:{},byKind:{},byProfile:{},total:{}}

function grade(track,s){
  const seen=new Set()
  let wrong=false
  for(const [i,q] of track.entries()){
    if(!q.event)continue
    const j=s.links.findIndex(l=>same(q.event,l))
    if(j<0||seen.has(j)||i<s.crossed[j]||i>=(s.crossed[j+1]??Infinity))wrong=true
    else seen.add(j)
  }
  const v=track.at(-1),goal=s.truth.at(-1)
  const f=!v.pending&&v.floor===goal.floor
  const d=distance(v.point,goal.point)
  const joint=f&&d<=5&&!wrong&&seen.size===2&&v.paid===s.links[1].to.paid
  let n=0,hit5=0
  for(let i=s.crossed[1];i<track.length;i++){
    const e=track[i],t=s.truth[i]
    hit5+=+(!e.pending&&e.floor===t.floor&&distance(e.point,t.point)<=5)
    n++
  }
  return {cases:1,wrong:+wrong,end5:+(f&&d<=5),end3:+(f&&d<=3),endPending:+v.pending,endJoint:+joint,
     first:+seen.has(0),second:+seen.has(1),points:n,hit5}
}
function merge(out,k,values){
  const r=out[k]??={}
  for(const [a,b] of Object.entries(values))r[a]=(r[a]??0)+b
}
function visit(map,probe){
  const station=report.byStation[map.station]={}
  for(const s of chains(map,probe)){
    const [a,b]=s.links
    if(a.physicalId===b.physicalId)continue
    for(const k of keys){
      const {observations}=inject(s,k,noise)
      const runs=[History,Cabin].map(Type=>{
        const filter=new Type(map,s.origin,prior,probe)
        return observations.map(o=>{
          const status=filter.step(o)
          return {status,record:filter.moves.map(q=>({...q})),broken:filter.broken}
        })
      })
      const [old,newer]=runs.map(r=>grade(r.map(o=>o.status),s))
      const diff={won:+(newer.endJoint&&!old.endJoint),lost:+(old.endJoint&&!newer.endJoint),
        priorCrossing:0,mixed:0,hasCabinDisplacement:0,wonMixed:0}
      // Post-hoc diagnostics below cannot affect either model or their scores.
      if(b.kind==='elevator'&&old.endPending&&old.first){
        const v=runs[0][s.crossed[1]+4]
        const m=v.record.slice(0,-4)
        const j=m.findIndex(u=>Math.abs(u.h)>.12)
        const begin=s.truth.findIndex(q=>q.category==='elevator')
        if(!v.broken&&j>0&&distance(m[j-1].point,m.at(-1).point)>1.35){
          diff.priorCrossing=1
          const walking=observations.slice(begin,s.crossed[1]+1).some(o=>norm(o.delta)>.05)
          diff.hasCabinDisplacement=+walking
          const tick=s.crossed[1]-m.length+1+j
          if(!walking&&tick<begin){
            diff.mixed=1
            diff.wonMixed=diff.won
          }
        }
      }
      for(const group of [report.total,station,report.byKind[b.kind]??={},report.byProfile[k]??={}]) {
        merge(group,'control',old)
        merge(group,'cabin',newer)
        merge(group,'delta',diff)
      }
    }
  }
}
const root=fileURLToPath(home('../../station-guide/'))
for await(const item of extended(root,null,(app,grid,map)=>visit(map,strictPC(app,grid,map))))assert(report.byStation[item.station])
await stations((map,_,cfg)=>visit(map,strictMobile(cfg,map)))
assert.equal(Object.keys(report.byStation).length,105)
for(const [kind,table] of Object.entries(report.byKind)){
 for(const [key,n] of Object.entries(table.control)){
  const expected=previous.reduce((x,r)=>x+(r.total['to-'+kind+'/history']?.[key]??0),0)
  assert.equal(n,expected,kind+' '+key)
 }
}
assert.equal(report.total.control.cases,1225)
assert.deepEqual(report.source,pins())
console.log(report.total,report.byKind.elevator)
if(process.argv.includes('--save'))writeFileSync(home('cabin.json'),JSON.stringify(report)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('cabin.json'))
