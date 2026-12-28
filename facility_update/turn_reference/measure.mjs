import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {animation,gap,reference} from './reference.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {root} from '../surface_set/run.mjs'
import {grade} from '../terrain/measure.mjs'
import {memory} from '../stair_memory/model.mjs'
import {finish} from '../core_landing/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {distance} from '../surface.mjs'

const read=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const valid=q=>q&&!q.pending&&Array.isArray(q.point)&&q.point.length===3&&q.point.every(Number.isFinite)
const add=(s,k,n=1)=>s[k]=(s[k]??0)+n
const metric=(s,k,v)=>{assert.ok(Number.isFinite(v));((s.errors??={})[k]??=[]).push(v)}
const summary=s=>{
  for(const [k,a] of Object.entries(s.errors??{})){
    a.sort((x,y)=>x-y)
    const rd=x=>Math.round(x*1000)/1000
    s.errors[k]={n:a.length,mean:rd(a.reduce((x,y)=>x+y,0)/a.length),
      p50:rd(a[Math.floor((a.length-1)*.5)]),p90:rd(a[Math.floor((a.length-1)*.9)])}
  }
}
export function cap(total,absent){
  assert.ok(Number.isInteger(total)&&total>0&&Number.isInteger(absent)&&absent>=0&&absent<=total)
  const threshold=Math.ceil(total*95/100),ceiling=total-absent
  return {total,absent,ceiling,ceilingPct:Math.round(ceiling*1e6/total)/1e4,threshold,
    deficit:Math.max(0,threshold-ceiling)}
}

// The tracker sees no route, expected ID, step category, future event or floor.
// Capture both public pose and leading latent hypothesis without changing it.
export function capture({grid,map,probe,origin},observations,create=memory){
  const m=create({grid,map,probe,origin,prior})
  const path=[],lead=[],shown=[]
  for(const {ms,delta,pressure} of observations){
    const q=m.step({ms,delta:delta.slice(),pressure})
    const b=m.t.beam[0]
    const head=b?{point:b.w.point.slice(),paid:b.w.paid>=0,floor:b.level,flight:grid.flight(b.w.i)}:null
    const corresponds=valid(q)&&head&&gap(head.point,q.point)<1e-6&&q.paid===head.paid&&q.floor===head.floor
    path.push(q)
    lead.push(head)
    shown.push({...q,point:q.point?.slice(),flight:corresponds?head.flight:null})
  }
  return {path,lead,shown}
}

// Stage score is conditional on a directed physical connection, not the
// nearest point of the truth path. Missing output remains in the denominator.
export function assess(s,q,r){
  assert.ok(r.floor===null&&r.t>0&&r.t<1)
  add(s,'total')
  if(!valid(q)){add(s,'missing');return}
  const xy=distance(q.point,r.point),y=Math.abs(q.point[1]-r.point[1])
  add(s,'horizontal3',+(xy<=3));add(s,'horizontal5',+(xy<=5));add(s,'height05',+(y<=.5))
  add(s,'xy5Height05',+(xy<=5&&y<=.5))
  metric(s,'horizontalM',xy);metric(s,'heightM',y)
  if(q.paid!==r.paid){add(s,'fareMismatch');return}
  const f=q.flight
  if(!f){add(s,'noFlight');return}
  if(f.id!==r.link.id||gap(f.a,r.link.from.point)>1e-5||gap(f.b,r.link.to.point)>1e-5){
    add(s,'wrongDirectedFlight');return
  }
  assert.ok(Number.isFinite(f.t)&&f.t>=0&&f.t<=1)
  add(s,'matched')
  const dt=Math.abs(f.t-r.t)
  metric(s,'progressPP',dt*100)
  metric(s,'alongM',dt*r.length)
  add(s,'progress10PP',+(dt<=.10))
  add(s,'joint',+(xy<=5&&y<=.5&&dt<=.10))
}
function ends(s,q,ref){
  add(s,'total')
  if(!valid(q)){add(s,'missing');return}
  const xy=distance(q.point,ref.point),dy=Math.abs(q.point[1]-ref.point[1])
  const floor=q.floor===ref.floor,fare=q.paid===ref.paid
  add(s,'sameFloor5',+(xy<=5&&floor))
  add(s,'supportedPose',+(xy<=.30&&dy<=.30&&floor&&fare))
  metric(s,'horizontalM',xy);metric(s,'heightM',dy)
}
export function evaluate(result,refs,prediction){
  const {timeline,spans}=refs
  const {shown,lead}=prediction
  assert.equal(timeline.length,shown.length)
  assert.equal(timeline.length,lead.length)
  add(result,'walks')
  add(result,'points',timeline.length)
  add(result,'flights',spans.length)
  for(const {start,end,link} of spans){
    add(result,link.to.point[1]>link.from.point[1]?'up':'down')
    ends(result.entry??={},shown[start],link.from)
    ends(result.exit??={},shown[end],link.to)
    for(let i=start+1;i<end;i++){
      const ref=timeline[i]
      assess(result.display??={},shown[i],ref)
      assess(result.leading??={},lead[i],ref)
      const section=ref.t<1/3?'first':ref.t<2/3?'middle':'last'
      assess(result[section]??={},shown[i],ref)
    }
  }
}

export async function run(){
  const sites=await animation(root),ref=read('../stair_memory/summary.json').sets
  const byMap={},total={},old={},seen=new Map()
  let flights=0,frames=0,paths=0
  await visitCore(row=>{
    const key=row.map.key,hash=JSON.stringify([row.origin,row.observations])
    const cache=seen.get(key)??new Set()
    if(cache.has(hash)||cache.size>=4)return
    const seq=cache.size
    cache.add(hash);seen.set(key,cache)
    const {map,grid,origin,probe}=row
    const predictions=[]
    for(let k=0;k<2;k++){
      const seed=19101+(key==='ddp'?0:8)+seq*2+k
      const records=ref[key].filter(v=>v.seed===seed&&v.seq===seq)
      assert.equal(records.length,1)
      const expected=records[0].recovered
      const model=capture({map,grid,origin,probe},perturb(row.observations,seed))
      const g=grade(row,model.path)
      for(const name of ['hit5','hit3','missed','wrongXY','wrongFloor','both']){
        assert.equal(g[name],expected[name])
        add(old,name,g[name])
      }
      assert.equal(g.noCabinReference,expected.absent)
      assert.equal(model.path.length,expected.points)
      add(old,'absent',g.noCabinReference)
      predictions.push(model)
    }
    // Resolve original frames only after both traces have finished.
    const r=reference(row,sites[key])
    paths++;flights+=r.spans.length;frames+=r.frames
    for(const model of predictions){
      evaluate(total,r,model)
      evaluate(byMap[key]??={},r,model)
    }
  },{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site!=='gangnam'&&kind==='stairs'})
  assert.equal(paths,8)
  assert.equal(total.points,8078);assert.equal(old.absent,684)
  assert.equal(total.display.total,old.absent);assert.equal(total.walks,16)
  assert.equal(total.flights,36)
  for(const group of [total,...Object.values(byMap)])for(const item of Object.values(group)){
    if(typeof item==='object')summary(item)
  }
  return {synthetic:true,fieldVerified:false,matchedPrior:true,unique:{paths,flights,frames},
    strict:cap(total.points,old.absent),original:old,total,byMap}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const report=await run()
  if(process.argv.includes('--check'))assert.deepEqual(report,read('result.json'))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
  const {byMap,...overall}=report
  console.log(JSON.stringify(overall))
}
