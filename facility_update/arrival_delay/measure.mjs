import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {reader,copy,step} from './display.mjs'
import {controls,variants} from './controls.mjs'
import {root} from '../surface_set/run.mjs'
import {animation,reference} from '../turn_reference/reference.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {perturb} from '../floor_bank/experiment.mjs'
import {grade} from '../terrain/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {individual,returnGrade} from '../stair_pair/measure.mjs'
import {checkMotion} from '../stair_recovery/measure.mjs'
import {distance} from '../surface.mjs'

const methods=['raw','fast','exit','turn','level','quiet'],delays=[0,1,2,4,10]
const add=(s,k,n=1)=>s[k]=(s[k]??0)+n
const read=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const visible=p=>p&&!p.pending&&p.point?.every(Number.isFinite)
const same=(p,r)=>!!(visible(p)&&r&&r.floor===p.floor&&distance(p.point,r.point)<=5)
const atDoor=(p,r)=>same(p,r)&&p.paid===r.paid&&distance(p.point,r.point)<=.3&&Math.abs(p.point[1]-r.point[1])<=.3
const key=d=>'s'+(d/2)

function point(out,p,r){
  add(out,'total')
  if(!r){add(out,'absent');return}
  if(!visible(p)){add(out,'missing');return}
  if(p.floor!==r.floor)add(out,'wrongFloor')
  else add(out,distance(p.point,r.point)<=5?'same5':'far')
  if(atDoor(p,r))add(out,'sameDoor')
}
export function gradePass(s,path,truth,{start,end,link}){
  add(s,'count')
  point(s.entry??={},path[start],truth[start])
  const bad=path.slice(start+1,end)
  add(s,'prematureFloor',+bad.some(p=>visible(p)&&p.floor===link.to.floor))
  add(s,'prematureCue',+bad.some(p=>p.event?.directionId===link.directionId))
  add(s,'earlyTicks',bad.filter(p=>visible(p)&&p.floor===link.to.floor).length)
  const before=path.slice(end,end+11)
  const first=before.findIndex((p,j)=>same(p,truth[end+j])&&p.floor===link.to.floor)
  const event=before.findIndex(p=>p.event?.directionId===link.directionId)
  for(const d of delays){
    const k=key(d)
    const a=(s.delay??={})[k]??={}
    point(a,path[end+d],truth[end+d]?.floor===link.to.floor?truth[end+d]:null)
    add(a,'byTime5',+(first>=0&&first<=d))
    add(a,'cueByTime',+(event>=0&&event<=d))
  }
  add(s,'relapse',+(first>=0&&before.some((p,j)=>j>first&&truth[end+j]?.floor===link.to.floor&&
    !same(p,truth[end+j]))))
}
export function gradeControl(s,paths,{start,link}){
  const tail=paths.slice(start+1)
  add(s,'n')
  add(s,'wrongFloor',+tail.some(p=>visible(p)&&p.floor!==link.from.floor))
  add(s,'targetCue',+tail.some(p=>p.event?.directionId===link.directionId))
  add(s,'verticalCue',+tail.some(p=>p.event&&p.event.kind!=='gate'))
  add(s,'wrongFare',+tail.some(p=>visible(p)&&p.paid!==link.from.paid))
  add(s,'endMissing',+!visible(tail.at(-1)))
  add(s,'endCorrectFloor',+(visible(tail.at(-1))&&tail.at(-1).floor===link.from.floor&&tail.at(-1).paid===link.from.paid))
}
function oldRecord(row,path,firstLost){
  const g=grade(row,path),v=vertical(row,path)
  return {points:path.length,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,
    wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,
    gate:g.gate,gateEarly:g.gateEarly,gateWrong:g.gateWrong,end5:g.end5,dead:+(firstLost>=0),
    ...v,...individual(row.events,path),all:+(g.gateEnd&&v.complete),motion:checkMotion(path)}
}

function compare(row,seed,seq,ref,refs,tests,report){
  const obs=perturb(row.observations,seed),t=reader({graph:row.graph,origin:row.origin})
  // Checkpoints are stored only for offline branching. No expected landmark
  // or event time is passed to the step function, not even at a fork.
  const forks=new Map(tests.map(q=>[q.cut,null]))
  let firstLost=-1
  const outputs=obs.map((s,i)=>{
    const v=step(t,s)
    if(!t.filter.beam.length&&firstLost<0)firstLost=i
    if(forks.has(i))forks.set(i,copy(t))
    return v
  })
  const original=oldRecord(row,outputs.map(o=>o.raw),firstLost)
  const expected=ref.reports.find(r=>r.seed===seed&&r.key===row.map.key+'_stairs'&&r.seq===seq)
  assert.ok(expected)
  const {turn,...locked}=expected.q
  assert.deepEqual(original,locked)
  assert.equal(expected.firstLost,firstLost)
  add(report,'walks')
  for(const name of methods){
    const path=outputs.map(o=>o[name])
    const s=report[name]??={}
    const r=oldRecord(row,path,firstLost)
    for(const [k,n] of Object.entries(r))if(typeof n==='number')add(s,k,n)
    add(s,'jumps',r.motion.over1_5)
    const byMap=(s.byMap??={})[row.map.key]??={}
    for(const span of refs.spans){
      gradePass(s.stairs??={},path,row.truth,span)
      point(byMap,path[span.end],row.truth[span.end])
    }
  }
  for(const test of tests){
    const {cut,input,span,name}=test
    const alt=perturb(input,seed)
    assert.deepEqual(alt.slice(0,cut+1),obs.slice(0,cut+1))
    const next=copy(forks.get(cut))
    const rows=outputs.slice(0,cut+1).concat(alt.slice(cut+1).map(s=>step(next,s)))
    if(name==='midBack'&&span===refs.spans[0]&&turn){
      const g=returnGrade({base:row.truth[span.start],j:span.start},rows.map(o=>o.raw))
      assert.deepEqual({...g,dead:+!next.filter.beam.length},turn)
      add(report,'lockedTurns')
    }
    for(const method of methods){
      const s=report[method].controls??={}
      const path=rows.map(o=>o[method])
      if(name==='trueStop'){
        const out=s[name]??={}
        add(out,'n')
        const post=path.slice(span.end)
        add(out,'cue',+post.some(q=>q.event?.directionId===span.link.directionId))
        add(out,'correctAt5',+same(post.at(-1),row.truth[span.end]))
        add(out,'missingAt5',+!visible(post.at(-1)))
        add(out,'early',+path.slice(span.start+1,span.end).some(q=>q.event?.directionId===span.link.directionId))
      }else gradeControl(s[name]??={},path,span)
    }
  }
}

export async function run(){
  const ref=read('../approach_graph/stairs.json'),sites=await animation(root)
  const report={synthetic:true,fieldVerified:false,first:{},second:{},coverage:{}}
  const seen=new Map(),remaining=[]
  await visitCore(row=>{
    const site=row.map.key,cache=seen.get(site)??new Set()
    const hash=JSON.stringify([row.origin,row.observations])
    if(cache.has(hash)||cache.size>=4)return
    const seq=cache.size
    cache.add(hash);seen.set(site,cache)
    assert.deepEqual(row.graph.stats,ref.stats[site])
    const refs=reference(row,sites[site]),tests=[]
    for(const span of refs.spans){
      const list=controls(row,refs,span,sites[site])
      for(const name of variants)if(list.some(t=>t.name===name))add(report.coverage,name)
      for(const t of list){
        if(t.name==='nearBack')remaining.push(t.remaining)
        if(t.name==='parallel')add(report.coverage,'parallelM'+t.run)
        tests.push({...t,span})
      }
    }
    for(const [label,offset] of [['first',19101],['second',20101]])for(let k=0;k<2;k++){
      const seed=offset+(site==='ddp'?0:8)+2*seq+k
      compare(row,seed,seq,ref,refs,tests,report[label])
    }
    console.error('verified walks',report.first.walks+report.second.walks)
  },{limit:4,compileStation:fullMap,allow:(site,m)=>site!=='gangnam'&&m==='stairs'})
  for(const s of [report.first,report.second]){
    assert.equal(s.walks,16)
    for(const k of methods){
      assert.equal(s[k].stairs.count,36)
      assert.equal(s[k].points,8078)
      assert.equal(s[k].absent,684)
      assert.equal(s[k].points,s[k].hit5+s[k].missed+s[k].absent+s[k].wrongXY+s[k].wrongFloor+s[k].both)
    }
  }
  remaining.sort((a,b)=>a-b)
  if(remaining.length)report.nearRemainingCm={min:Math.round(remaining[0]*1000)/10,
    mid:Math.round(remaining[Math.floor(remaining.length/2)]*1000)/10,max:Math.round(remaining.at(-1)*1000)/10}
  return report
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const result=await run()
  if(process.argv.includes('--check'))assert.deepEqual(result,read('result.json'))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(result,null,2)+'\n')
  console.log(result.coverage,result.nearRemainingCm)
  for(const s of [result.first,result.second])for(const k of methods){
    const r=s[k]
    console.log(k,r.hit5,r.missed,r.wrongFloor,r.stairs.prematureFloor,r.stairs.prematureCue,
      Object.values(r.stairs.delay).map(p=>[p.same5??0,p.byTime5,p.cueByTime]),
      Object.values(r.controls).map(c=>[c.n,c.wrongFloor??c.missingAt5,c.targetCue??c.correctAt5]))
  }
}
