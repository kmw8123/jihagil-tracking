import {createHash} from 'node:crypto'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {stations} from '../arrival/harness.mjs'
import {distance,evaluate} from '../arrival/scenes.mjs'
import {assess} from '../velocity/station.mjs'
import {Confirmation} from '../arrival/confirm.mjs'
import {DelayedWalk} from './delayed.mjs'
import {read,here,pin,restore,sources} from './cache.mjs'
import {cases,core,extension} from './cases.mjs'
import {replay} from './replay.mjs'

const arms={base:null,confirm:Confirmation,traverse:DelayedWalk}
const digest=()=>Object.fromEntries(['PLAN.md','delayed.mjs','session.mjs','traversal.mjs','replay.mjs','compare.mjs','cache.json',
 '../walk.mjs','../arrival/session.mjs','../arrival/confirm.mjs','../arrival/arrival.mjs','../arrival/late.mjs','../landing.mjs','../velocity/context.mjs'].map(f=>[f,pin(f)]))
const memo=read('cache.json')
assert.deepEqual(sources(),memo.source)
const report={synthetic:true,fieldVerified:false,deployed:false,source:digest(),stations:{},total:{},liveChecks:0}
const ref=['replay','extension','stress'].map(n=>read('../arrival/'+n+'.json'))
const rows=(name)=>ref[core.includes(name)?0:extension.includes(name)?1:2]
const equal=(a,b)=>a.floor===b.floor&&a.paid===b.paid&&distance(a.point,b.point)<.05&&Math.abs(a.point[1]-b.point[1])<.15
const supported=l=>l.directionKnown&&!l.simulationOnly&&l.provenance!=='inferred'
function score(o,link,name,s,run,back){
  const a=o[name]??={}
  for(const k of Object.keys(run)){
    const q=a[k]??={n:0,paired:0,first:0,early:0,changed:0,wrong:0,hit:0,hitPaired:0,three:0,missing:0}
    q.n++
    const {output,diag}=run[k]
    const transitions=output.filter(v=>v.transition),r=output.at(-1)
    const round=name==='roundtrip'
    const paired=!!back&&supported(link)
    if(paired)q.paired++
    const first=diag.transitions[0]===link&&transitions[0]?.ms>=s.end&&(!round||transitions[0].ms<=s.end+4000)
    if(transitions.length)q.changed++
    if(r.status!=='mapped')q.missing++
    if(name==='almost'){if(transitions.length)q.wrong++;continue}
    if(first)q.first++
    const early=transitions.some((v,i)=>v.ms<(i===0?s.end:s.last))
    if(early)q.early++
    const correct=diag.transitions.every((l,i)=>i===0?l===link:i===1&&round&&l===back)
    if(!correct)q.wrong++
    const end=round?link.from:link.to
    if(first&&!early&&correct&&transitions.length===(round?2:1)&&r.status==='mapped'&&r.floor===end.floor){
      if(distance(r.point,end.point)<=5){q.hit++;if(paired)q.hitPaired++}
      if(distance(r.point,end.point)<=3)q.three++
    }
  }
}

function measure(link,name,s,entry,back){
  const {output,diag}=entry
  const end=output.at(-1)
  let r={}
  if(core.includes(name)){
    const q=assess(link,name==='extraSlow'?'slow':name,s.input,entry)
    r={n:1,hit:+q.hit,three:+q.three,wrong:+q.wrong,early:+q.early}
  }else if(extension.includes(name))r=evaluate(s,output)
  else{
    const v={}
    score(v,link,name,s,{one:entry},back)
    r=v[name].one
  }
  if(core.includes(name)||extension.includes(name))r.otherLink=+diag.transitions.some(l=>l!==link)
  const rejoins=output.filter(o=>o.rejoined)
  r.rejoins=rejoins.length
  r.unmapped=+(end.status!=='mapped')
  if(name==='almost'||s.back){
    const last=s.last??(s.input.events.at(-1).untilNs/1e6-5000)
    r.falseReturn=+rejoins.some(o=>o.ms<last)
    r.home=+(!r.falseReturn&&!r.wrong&&rejoins.length===1&&end.status==='mapped'&&end.floor===link.from.floor&&
          distance(end.point,link.from.point)<=5)
  }else r.falseReturn=+!!rejoins.length
  return r
}
function add(t,name,results){
  const group=t[name]??={}
  for(const [arm,row] of Object.entries(results)){
    const sum=group[arm]??={}
    for(const [k,x] of Object.entries(row))sum[k]=(sum[k]??0)+x
  }
  const diff=group.paired??={gained:0,lost:0,lost3:0,newWrong:0,averted:0}
  const {confirm:a,traverse:b}=results
  diff.gained+=+(!a.hit&&b.hit);diff.lost+=+(a.hit&&!b.hit);diff.lost3+=+(a.three&&!b.three)
  diff.newWrong+=+(!a.wrong&&b.wrong);diff.averted+=+(a.wrong&&!b.wrong)
}
function verify(key,table){
  for(const [name,g] of Object.entries(table)){
    const source=rows(name),target=key?source.stations[key]:source.total
    for(const arm of ['base','confirm']){
      const a=target[name][arm]
      for(const [k,v] of Object.entries(g[arm]))if(Object.hasOwn(a,k))
        assert.equal(v,a[k],JSON.stringify([key,name,arm,k,v,a[k]]))
    }
  }
}
await stations((key,cfg,links)=>{
  const h=createHash('sha256'),station=report.stations[key]={}
  let n=0
  for(const [index,link] of links.entries()){
    const back=links.find(x=>supported(x)&&equal(link.from,x.to)&&equal(link.to,x.from))
    for(const [name,s] of cases(cfg,link)){
      if(s.excluded)continue
      const data=restore(key,index,name,s.input.heading)
      h.update(JSON.stringify([index,name,data]));n++
      const results={}
      for(const [arm,Detector] of Object.entries(arms)){
        const run=replay(cfg,s.start,s.input.heading,Detector,data)
        if(index===0&&['almost','nominal','roundtrip'].includes(name)){
          assert.deepEqual(run,replay(cfg,s.start,s.input.heading,Detector,null,s.input.events))
          report.liveChecks++
        }
        results[arm]=measure(link,name,s,run,back)
      }
      add(station,name,results);add(report.total,name,results)
    }
  }
  assert.equal(h.digest('hex'),memo.stations[key].hash)
  assert.equal(n,memo.stations[key].trials)
  verify(key,station)
  console.log(key,n)
})
verify(null,report.total)
assert.deepEqual(digest(),report.source)
for(const [k,{base:b,confirm:c,traverse:t,paired:d}] of Object.entries(report.total))
 console.log(k,b.hit,c.hit,t.hit,'wrong',b.wrong,c.wrong,t.wrong,'home',t.home??'-','early',t.early,t.falseReturn,'lost',d.lost)
if(process.argv.includes('--save'))writeFileSync(here('report.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
else if(!process.argv.includes('--preview'))assert.deepEqual(report,read('report.json'))
