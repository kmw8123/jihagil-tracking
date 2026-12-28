import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {home,read,sum} from '../prepare.mjs'
import {stations} from '../stations.mjs'
import {strictPC,strictMobile} from '../strict_probe.mjs'
import {extended} from '../maps/pc.mjs'
import {chains} from '../chain_scenes.mjs'
import {PauseAware} from './pause.mjs'
import {scenes,signal} from '../scenes.mjs'
import {Consensus} from './model.mjs'
import {distance,advance} from '../surface.mjs'
import {regenerate,observations} from './city.mjs'
const prior=read('calibration.json').prior
const bank=l=>l.bankId??l.physicalId
const same=(a,b)=>a.kind===b.kind&&bank(a)===bank(b)&&a.from.floor===b.from.floor&&
 a.to.floor===b.to.floor&&a.from.paid===b.from.paid&&a.to.paid===b.to.paid
const files=['cabin.json','chain_scenes.mjs','strict_probe.mjs','calibration.json',
    ...['city.mjs','city_run.mjs','city.json','pause.mjs','pause_run.mjs','PAUSE.md','landing.mjs','model.mjs'].map(x=>'consensus/'+x)]
const pins=()=>Object.fromEntries(files.map(f=>[f,sum(f)]))
const earlier=read('consensus/city.json')
for(const [f,h] of Object.entries(earlier.source))assert.equal(sum(f),h)
const report={source:pins(),fieldVerified:false,synthetic:true,
  negative:{},routes:0,excluded:{},byProfile:{},byKind:{},stations:{},total:{}}
function grade(track,s){
  const at=track[s.exit]
  const exit5=+(!at.pending&&at.floor===s.truth[s.exit].floor&&distance(at.point,s.truth[s.exit].point)<=5)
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
  return {cases:1,exit5,wrong:+wrong,end5:+(f&&d<=5),end3:+(f&&d<=3),endPending:+!!v.pending,endJoint:+joint,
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
function visit(map,probe){
  const row=report.stations[map.station]={attempted:0,used:0,control:0,current:0,raw:0}
  for(const s of scenes({...map,links:map.links.filter(l=>l.kind==='gate'&&l.eligible)},probe)){
    if(!s.negative)continue
    for(const profile of ['clean','right','long']){
      const seq=signal(s,profile)
      const [a,b]=[Consensus,PauseAware].map(Type=>{
        const m=new Type(map,s.origin,prior,probe)
        return seq.map(o=>m.step(o)).some(q=>!!q.event)
      })
      merge(report.negative,s.category+'/'+profile,{cases:1,old:+a,current:+b,introduced:+(b&&!a)})
    }
  }
  for(const s of chains(map,probe)){
    const [a,b]=s.links
    if(a.physicalId===b.physicalId)continue
    report.routes++
    const standard=regenerate(s,probe),quick=regenerate(s,probe,true)
    const profiles=['level','drift','absent','run']
    if(b.kind==='escalator')profiles.push('stand')
    for(const k of profiles){
      row.attempted++
      const trial=k==='run'?quick:standard
      if(!trial){report.excluded[k]=(report.excluded[k]??0)+1;continue}
      row.used++
      const obs=observations(trial,k)
      const [old,next]=[Consensus,PauseAware].map(Type=>{
        const f=new Type(map,trial.origin,prior,probe)
        return obs.map(x=>f.step(x))
      })
      const [v,w,base]=[old,next,raw(map,trial.origin,obs)].map(r=>grade(r,trial))
      row.control+=v.end5;row.current+=w.end5;row.raw+=base.end5
      for(const x of ['first','second','wrong','endJoint'])delete base[x]
      for(const group of [report.total,report.byKind[b.kind]??={},report.byProfile[k]??={}]){
        merge(group,'control',v);merge(group,'current',w);merge(group,'raw',base)
        merge(group,'delta',{lost5:+(v.end5&&!w.end5),added5:+(w.end5&&!v.end5),
          lostJoint:+(v.endJoint&&!w.endJoint),addedJoint:+(!v.endJoint&&w.endJoint),
          early:+next.some((q,j)=>q.spatial&&j<trial.crossed[1]),
          posOnly:+next.some(q=>q.spatial&&!q.event)})
      }
    }
  }
}
const root=fileURLToPath(home('../../station-guide/'))
for await(const item of extended(root,null,(app,grid,map)=>visit(map,strictPC(app,grid,map))))assert(report.stations[item.station])
await stations((map,_,cfg)=>visit(map,strictMobile(cfg,map)))
assert.equal(Object.keys(report.stations).length,105)
assert.equal(report.routes,245)
assert.equal(report.total.current.cases+Object.values(report.excluded).reduce((x,y)=>x+y,0),1003)
assert.deepEqual(report.source,pins())
for(const [k,g] of Object.entries(earlier.byProfile)){
  assert.deepEqual(report.byProfile[k].control,g.current)
  assert.deepEqual(report.byProfile[k].raw,g.raw)
}
assert.deepEqual(report.excluded,earlier.excluded)
console.log(report.negative,report.total)
for(const [k,x] of Object.entries({...report.byProfile,total:report.total}))
 console.log(k,x.current.cases,x.raw.end5,x.control.end5,x.current.end5,x.current.endJoint,x.current.wrong,x.current.exit5,x.delta)
if(process.argv.includes('--save'))writeFileSync(home('consensus/pause.json'),JSON.stringify(report)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('consensus/pause.json'))
