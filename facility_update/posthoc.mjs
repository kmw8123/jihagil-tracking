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
const doc={source:Object.fromEntries([...priorReports,'posthoc.mjs','POSTHOC.md'].map(f=>[f,sum(f)])),
    synthetic:true,postHoc:true,fieldVerified:false,total:{},byKind:{},byProfile:{},byStation:{}}
function mark(a,k,n=1){a[k]=(a[k]??0)+n}

// The model receives the same observations as before. Retain a sensor-only
// snapshot after every sample for later classification. Do not query the
// true facility, its geometry, or timing inside step or in the forward pass.
function replay(map,origin,obs,probe){
  const estimator=new History(map,origin,prior,probe)
  return obs.map(sample=>{
    const r=estimator.step(sample)
    const snapshot=Object.assign(Object.create(History.prototype),estimator,{
      moves:estimator.moves.map(q=>({...q})),height:estimator.height.slice()
    })
    return {r,snapshot}
  })
}
function diagnose(snapshot,ref){
  const m=snapshot
  if(m.floor!==ref.from.floor||m.paid!==ref.from.paid)return 'origin-zone'
  if(m.broken)return 'gap'
  if(!m.vertical)return 'flat'
  const hist=m.height
  if(hist.length<5||Math.max(...hist)-Math.min(...hist)>.35||Math.abs(hist[4]-hist[0])>.12)return 'unstable'
  const dh=hist.at(-1),dy=ref.to.point[1]-ref.from.point[1]
  if(Math.abs(dh)<1.5||Math.sign(dh)!==Math.sign(dy)||Math.abs(dh-dy)>Math.max(.5,.15*Math.abs(dy)))return 'height'
  const track=m.moves.slice(0,-4)
  const i=track.findIndex(q=>Math.abs(q.h)>.12)
  if(i<0)return 'no-start'
  const leg=track.slice(i)
  if(Math.max(...leg.map(q=>Math.sign(dh)*q.h))-Math.abs(dh)>.35)return 'peak'
  const a=track[i-1]?.point??m.origin.point
  const d=distance(a,track.at(-1).point)
  if(ref.kind==='elevator'?d>1.35:d<1||distance(ref.from.point,ref.to.point)<1)return 'horizontal'
  // Re-evaluate a past state without committing it. Relax exactly one
  // restriction per probe. The real output remains untouched.
  const accepted=q=>q?.link?.eligible&&q.weight>=.8&&same(q.link,ref)
  const fake=(origin,path)=>({point:path.at(-1)??origin.point,crossings:0,paid:origin.paid})
  const rerun=(extra)=>Object.assign(Object.create(History.prototype),m,extra).landing()
  if(accepted(rerun({probe:fake})))return 'walkability'
  if(accepted(rerun({links:[ref]})))return 'competing'
  if(accepted(rerun({links:[ref],probe:fake})))return 'compound'
  return 'fit'
}
function visit(map,probe){
  const table=doc.byStation[map.station]={}
  for(const s of chains(map,probe)){
    const [a,b]=s.links
    if(a.physicalId===b.physicalId)continue
    for(const k of keys){
      const {observations}=inject(s,k,noise)
      const path=replay(map,s.origin,observations,probe)
      const first=path.some(({r},i)=>r.event&&same(r.event,a)&&i>=s.crossed[0]&&i<s.crossed[1])
      const second=path.some(({r},i)=>r.event&&same(r.event,b)&&i>=s.crossed[1])
      const last=path.at(-1).r
      const end5=!last.pending&&last.floor===s.truth.at(-1).floor&&distance(last.point,s.truth.at(-1).point)<=5
      const tags=['cases']
      if(first)tags.push('first')
      if(second)tags.push('second')
      if(end5)tags.push('end5')
      if(last.pending){
        tags.push('endPending')
        const index=s.crossed[1]+4
        const reason=!first?'first-missed':b.kind==='gate'?'gate-pressure':diagnose(path[index].snapshot,b)
        tags.push('cause-'+reason)
      }else if(!end5)tags.push('otherLoss')
      for(const record of [table,doc.total,doc.byProfile[k]??={},doc.byKind[b.kind]??={}])
        for(const tag of tags)mark(record,tag)
    }
  }
}
const root=fileURLToPath(home('../../station-guide/'))
for await(const item of extended(root,null,(app,grid,map)=>visit(map,strictPC(app,grid,map))))assert(doc.byStation[item.station])
await stations((map,_,cfg)=>visit(map,strictMobile(cfg,map)))
assert.equal(Object.keys(doc.byStation).length,105)
for(const name of ['cases','first','second','end5','endPending']){
  for(const [kind,table] of Object.entries(doc.byKind)){
    const total=previous.reduce((n,r)=>n+(r.total['to-'+kind+'/history']?.[name]??0),0)
    assert.equal(table[name]??0,total,kind+' '+name)
  }
}
assert.equal(doc.total.endPending,414)
assert.equal(doc.total.cases,1225)
for(const [file,digest] of Object.entries(doc.source))assert.equal(sum(file),digest)
console.log(doc.total,doc.byProfile,doc.byKind)
if(process.argv.includes('--save'))writeFileSync(home('posthoc.json'),JSON.stringify(doc,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(doc,read('posthoc.json'))
