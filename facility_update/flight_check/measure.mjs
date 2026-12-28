import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {animation,reference} from '../turn_reference/reference.mjs'
import {cap,evaluate} from '../turn_reference/measure.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {root} from '../surface_set/run.mjs'
import {record} from '../corridor_graph/measure.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {returnCase} from '../stair_pair/measure.mjs'
import {perturb} from '../floor_bank/experiment.mjs'

const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
const add=(s,k,n=1)=>s[k]=(s[k]??0)+n

// Resolve only what the tracker publicly emitted against the complete static
// station inventory. The expected route and active beam are inaccessible here.
export function adapt(links,path){
  const index=new Map()
  for(const l of links){
    if(l.kind!=='stairs'||!l.eligible||!l.directionKnown||l.simulationOnly||l.observationOnly)continue
    index.set(l.directionId,index.has(l.directionId)?null:l)
  }
  return path.map(q=>{
    const f=q?.flight
    const l=f&&!q.pending&&index.get(f.direction)
    const flight=l&&Number.isFinite(f.progress)&&f.progress>=0&&f.progress<=1?
      {id:l.id,a:l.from.point.slice(),b:l.to.point.slice(),t:f.progress}:null
    return {...q,flight}
  })
}
function finalize(s){
  // This trial grades public outputs only. Do not report a hidden leader.
  delete s.leading
  for(const x of Object.values(s))for(const [k,v] of Object.entries(x.errors??{})){
    const a=v.sort((x,y)=>x-y),n=a.length
    const rd=x=>Math.round(x*1000)/1000
    x.errors[k]={n,mean:rd(a.reduce((a,b)=>a+b,0)/n),p50:rd(a[Math.floor((n-1)*.5)]),p90:rd(a[Math.floor((n-1)*.9)])}
  }
}
export function accumulate(s,refs,shown){
  evaluate(s,refs,{shown,lead:Array(shown.length).fill(null)})
  for(const [i,r] of refs.timeline.entries()){
    const q=shown[i]
    if(r.floor===null&&q?.pending&&q.flight)throw Error('Held flight was exposed')
    if(r.floor!==null&&q&&!q.pending&&q.flight)add(s,'reportedOnLabeledFrame')
  }
}
export async function run(){
  const expected=read('../approach_graph/stairs.json')
  const sites=await animation(root)
  const seen=new Map(),seeds=new Set(),byMap={},total={},strict={}
  let frames=0,flights=0,paths=0
  await visitCore(row=>{
    const site=row.map.key,key=site+'_stairs'
    assert.deepEqual(row.graph.stats,expected.stats[site])
    const cache=seen.get(site)??new Set(),hash=JSON.stringify([row.origin,row.observations])
    if(cache.has(hash)||cache.size>=4)return
    const seq=cache.size
    cache.add(hash);seen.set(site,cache)
    const negative=returnCase(row),traces=[]
    for(let k=0;k<2;k++){
      const seed=19101+(site==='ddp'?0:8)+2*seq+k
      const matches=expected.reports.filter(r=>r.key===key&&r.seq===seq&&r.seed===seed)
      assert.equal(matches.length,1)
      const {q,path,firstLost}=record(row,perturb(row.observations,seed),withStairs,negative,seed)
      assert.deepEqual({key,seq,seed,q,firstLost},matches[0])
      seeds.add(seed)
      for(const field of ['points','hit3','hit5','missed','absent','wrongXY','wrongFloor','both','vertical','correct5s','early','unmatched','all'])add(strict,field,q[field])
      traces.push(adapt(row.map.links,path))
    }
    // The official 3D frames are requested after both streams have finished.
    const refs=reference(row,sites[site])
    paths++;frames+=refs.frames;flights+=refs.spans.length
    for(const output of traces){
      accumulate(total,refs,output)
      accumulate(byMap[site]??={},refs,output)
    }
  },{limit:4,compileStation:fullMap,allow:(site,m)=>site!=='gangnam'&&m==='stairs'})
  assert.deepEqual([...seeds].sort((a,b)=>a-b),Array.from({length:16},(_,i)=>19101+i))
  assert.equal(paths,8);assert.equal(total.walks,16);assert.equal(total.flights,36)
  assert.equal(strict.points,8078);assert.equal(strict.absent,684)
  assert.equal(total.display.total,strict.absent)
  assert.equal(strict.points,strict.hit5+strict.absent+strict.missed+strict.wrongXY+strict.wrongFloor+strict.both)
  for(const s of [total,...Object.values(byMap)])finalize(s)
  const ceiling=cap(strict.points,strict.absent)
  const old=read('../turn_reference/result.json')
  assert.deepEqual({paths,frames,flights},old.unique)
  assert.deepEqual(ceiling,old.strict)
  assert.equal(total.display.total,old.total.display.total)
  return {synthetic:true,fieldVerified:false,matchedReports:seeds.size,unique:{paths,flights,frames},strict,ceiling,total,byMap}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const d=await run()
  if(process.argv.includes('--check'))assert.deepEqual(d,read('result.json'))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(d,null,2)+'\n')
  const {byMap,...r}=d
  console.log(JSON.stringify(r))
}
