import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {home,read,sum,sha} from '../prepare.mjs'
import {stations} from '../stations.mjs'
import {strictPC,strictMobile} from '../strict_probe.mjs'
import {extended} from '../maps/pc.mjs'
import {chains} from '../chain_scenes.mjs'
import {inject} from '../challenge.mjs'
import {regenerate,observations} from './city.mjs'
import {dense} from './dense.mjs'
import {extraChains,gapIds} from './gaps.mjs'
import {Consensus} from './model.mjs'
import {distance} from '../surface.mjs'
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
import {Cabin} from '../cabin.mjs'
import {advance} from '../surface.mjs'
const control=read('cabin.json')
for(const [f,h] of Object.entries(control.source))assert.equal(sum(f),h)

const refs=['consensus/result.json','consensus/city.json']
for(const p of refs)for(const [k,h] of Object.entries(read(p).source))assert.equal(sum(k),h)
const paths=[...refs,...['supplement.mjs','dense.mjs','gaps.mjs','EXTRA.md'].map(k=>'consensus/'+k)]
const pins=()=>Object.fromEntries(paths.map(k=>[k,sum(k)]))
const report={source:pins(),synthetic:true,fieldVerified:false,stations:{},byKind:{},extra:{},retry:{},back:{},attempts:0,unresolved:0}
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
  let n=0,hit5=0,hit3=0,floor=0,pending=0,first5=0
  for(let i=s.crossed[1];i<track.length;i++){
    const e=track[i],t=s.truth[i]
    hit5+=+(!e.pending&&e.floor===t.floor&&distance(e.point,t.point)<=5)
    const ok=!e.pending&&e.floor===t.floor
    floor+=+ok;pending+=+!!e.pending
    hit3+=+(ok&&distance(e.point,t.point)<=3)
    if(n===0)first5=hit5
    n++
  }
  return {cases:1,wrong:+wrong,end5:+(f&&d<=5),end3:+(f&&d<=3),endPending:+!!v.pending,endJoint:+joint,
     first:+seen.has(0),second:+seen.has(1),points:n,hit5,hit3,floor,pending,endFloor:+f,first5,recovered:+(!first5&&f&&d<=5)}
}
function merge(out,k,values){
  const r=out[k]??={}
  for(const [a,b] of Object.entries(values))r[a]=(r[a]??0)+b
}
function raw(map,origin,observations){
  const heights=new Map()
  for(const l of map.links)for(const q of [l.from,l.to]){
    if(!q.floor)continue
    const a=heights.get(q.floor)??[];a.push(q.point[1]);heights.set(q.floor,a)
  }
  const levels=[...heights].map(([f,a])=>[f,a.sort((a,b)=>a-b)[Math.floor(a.length/2)]])
  let p=origin.point,floor=origin.floor
  return observations.map(o=>{
    p=advance(p,o.delta)
    if(o.pressure){
      const y=origin.point[1]-8434.5*Math.log(o.pressure/observations[0].pressure)
      floor=levels.reduce((a,b)=>Math.abs(a[1]-y)<=Math.abs(b[1]-y)?a:b)[0]
    }
    return {floor,point:p}
  })
}
function visit(map,probe,grid){
  const row=report.stations[map.station]={}
  function compare(s,obs,tag){
    const [old,next]=[Cabin,Consensus].map(Type=>{
      const estimator=new Type(map,s.origin,prior,probe)
      return grade(obs.map(x=>estimator.step(x)),s)
    })
    const ref=grade(raw(map,s.origin,obs),s)
    for(const k of ['endJoint','wrong','first','second'])delete ref[k]
    for(const bin of [report[tag],row[tag]??={},report.byKind[tag+'/'+s.links[1].kind]??={}]){
      merge(bin,'raw',ref);merge(bin,'control',old);merge(bin,'current',next)
      merge(bin,'diff',{added:+(!old.end5&&next.end5),lost:+(old.end5&&!next.end5)})
    }
  }
  if(gapIds.includes(map.station)){
    assert(grid)
    for(const s of extraChains(map,probe,grid)){
      for(const k of keys)compare(s,inject(s,k,noise).observations,'extra')
    }
  }
  for(const s of chains(map,probe)){
    const [a,b]=s.links
    if(a.physicalId===b.physicalId){
      for(const k of keys)compare(s,inject(s,k,noise).observations,'back')
    }else if(map.station==='st-1918'){
      for(const k of ['level','drift','absent','run']){
        if(regenerate(s,probe,k==='run'))continue
        report.attempts++
        const trial=regenerate(s,dense(probe,grid),k==='run')
        if(!trial){report.unresolved++;continue}
        compare(trial,observations(trial,k),'retry')
      }
    }
  }
}
const root=fileURLToPath(home('../../station-guide/'))
for await(const item of extended(root,null,(app,grid,map)=>visit(map,strictPC(app,grid,map),grid)))assert(report.stations[item.station])
await stations((map,_,cfg)=>visit(map,strictMobile(cfg,map)))
assert.equal(Object.keys(report.stations).length,105)
assert.equal(report.attempts,4)
assert.equal(report.back.current.cases,1585)
assert.deepEqual(report.source,pins())
console.log('new',Object.values(report.stations).filter(v=>v.extra).length,report.extra)
console.log('retry',report.attempts,report.unresolved,report.retry)
console.log('back',report.back)
if(process.argv.includes('--save'))writeFileSync(home('consensus/supplement.json'),JSON.stringify(report)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('consensus/supplement.json'))
