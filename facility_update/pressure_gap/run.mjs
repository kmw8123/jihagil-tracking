// Offline runner. Only origin, graph, prior and real-time causal prefixes
// reach each estimator. Dropout timing is assigned solely by this file.
import assert from 'node:assert/strict'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {avoid} from '../approach_graph/offset.mjs'
import {returnCase} from '../stair_pair/measure.mjs'
import {perturb,prior} from '../floor_bank/experiment.mjs'
import {make} from './model.mjs'
import {score,sum,joint} from './score.mjs'

const read=p=>readFileSync(new URL(p,import.meta.url))
function pins(){
  return Object.fromEntries(['model.mjs','run.mjs','score.mjs','../corridor_graph/model.mjs',
    '../approach_graph/measure.mjs','../approach_graph/offset.mjs','../approach_graph/other.json',
    '../core_surface/dataset.mjs','../corridor_graph/map.mjs','../floor_bank/experiment.mjs',
    '../calibration.json','../stair_pair/measure.mjs'].map(k=>[k,createHash('sha256').update(read(k)).digest('hex')]))
}
function clone(state){
  return Object.assign(Object.create(Object.getPrototypeOf(state)),state,
    {beam:state.beam.map(p=>({...p,queue:[...p.queue]})),h:state.h.slice()})
}
function baseline(input,obs,starts){
  const a=withStairs(input),b=make(input)
  const pre=new Map(),path=[]
  for(let i=0;i<obs.length;i++){
    if(starts.has(i))pre.set(i,[clone(a),clone(b)])
    const q=a.step(obs[i])
    assert.deepEqual(q,b.step(obs[i]))
    path.push(q)
  }
  return {pre,path}
}
function damaged(ref,obs,{j,n}){
  assert(j>=0&&j+n<=obs.length)
  const pair=ref.pre.get(j).map(clone)
  const result=pair.map(()=>ref.path.slice(0,j))
  for(let i=j;i<obs.length;i++){
    const tick=i<j+n?{...obs[i],pressure:null}:obs[i]
    for(let k=0;k<2;k++)result[k].push(pair[k].step(tick))
    assert.equal(result[0][i].pending,true)
    if(i<j+n)for(const p of result){
      assert.equal(p[i].pending,true)
      assert.equal(p[i].event,null)
    }
  }
  return {result,dead:pair.map(m=>+!m.beam.length)}
}
function cases(row){
  const gate=row.events.find(x=>x.kind==='gate')
  const landing=row.events.find(x=>x.kind===row.mode)
  let start=landing.sample
  while(start>0&&!row.truth[start-1])start--
  const points=row.truth.flatMap((q,i)=>q&&i>10&&i<row.truth.length-12&&
    Math.hypot(...row.observations[i].delta)>.1&&row.truth.slice(i-5,i+6).every(Boolean)&&
    row.events.every(e=>Math.abs(i-e.sample)>10)?[i]:[])
  const flat=points[Math.floor(points.length/2)]
  return [['initial',0],['flat',flat],['gate',gate.sample,gate],[row.mode+'_entry',start,landing],
    [row.mode+'_mid',Math.floor((start+landing.sample)/2),landing],
    [row.mode+'_arrival',landing.sample,landing]]
}
function trial(row,input,obs,seed,control,out){
  const c=seed?'drift':'clean'
  const casesHere=cases(row)
  const ref=baseline(input,obs,new Set(casesHere.map(v=>v[1])))
  const no=score(row,ref.path,{j:0,n:0})
  for(const k of ['ticks','hit5','hit3','unlabeled','missKnown']){
    const name=({ticks:'points',unlabeled:'absent',missKnown:'missed'})[k]??k
    assert.equal(no[k],control[name],k)
  }
  sum(out.cleanPressure[c]??={},no)
  const pairs=new Set()
  for(const [name,j,target] of casesHere){
    if(!Number.isInteger(j)||pairs.has(j)){
      sum(out.unsupported,{[name]:1});continue
    }
    pairs.add(j)
    for(const n of name==='flat'?[1,4,obs.length-j]:[1,4]){
      const count=n>4?'never':name
      const key=count+(n>4?'':'_'+n)
      const item={j,n,target}
      const {result:[base,candidate],dead}=damaged(ref,obs,item)
      const buckets=out.totals[c]??={}
      const stats=buckets[key]??={base:{},candidate:{}}
      for(const [k,p] of [base,candidate].entries()){
        const r=score(row,p,item)
        r.dead=dead[k]
        sum(k?stats.candidate:stats.base,r)
      }
      if(n>4)assert.deepEqual(base,candidate)
      if(name==='gate'&&n===4){
        const full=obs.map((q,i)=>i>=j&&i<j+n?{...q,pressure:null}:q)
        assert.deepEqual(stream(input,full,make).path,candidate)
        assert.deepEqual(stream(input,full.slice(0,j+n),make).path,candidate.slice(0,j+n))
        assert.deepEqual(stream(input,full,withStairs).path,base)
        out.prefixChecks++
      }
    }
  }
}
function negatives(row,input,seed,out){
  for(const name of ['stop','back','parallel',...(row.mode==='stairs'?['stairs_turn']:[])]){
    const stair=name==='stairs_turn'
    const a=stair?returnCase(row):avoid(row,name)
    if(!a){sum(out.unsupported,{[name]:1});continue}
    const obs=seed?perturb(a.data,seed):a.data
    const j=stair?a.j+Math.floor((row.events.find(e=>e.kind==='stairs').sample-a.j)/2):a.n
    const ref=baseline(input,obs,new Set([j]))
    const table=out.negative[seed?'drift':'clean']??={}
    const group=table[name]??={}
    function add(k,p){
      const invalid=q=>stair?q.event&&q.event.kind!=='gate':q.event?.kind==='gate'
      const target=stair?a.base:a.expected
      sum(group[k]??={},{runs:1,wrong:+p.some(invalid),wrongAfter:+p.slice(j).some(invalid),
        missing:+p.at(-1).pending,end5:+joint(p.at(-1),target)})
    }
    add('unmasked',ref.path)
    for(const n of [1,4]){
      const {result:[base,candidate]}=damaged(ref,obs,{j,n})
      add('base'+n,base)
      add('candidate'+n,candidate)
    }
  }
}
export async function run(log=()=>{}){
  const control=JSON.parse(read('../approach_graph/other.json'))
  const out={synthetic:true,fieldVerified:false,source:pins(),routes:{},prefixChecks:0,
    totals:{},negative:{},cleanPressure:{},unsupported:{},excludedLinks:{}}
  const seen={}
  const summary=await visitCore(row=>{
    const {graph,map,mode,origin,observations}=row
    const key=map.key+'_'+mode
    const priorRows=seen[key]??=new Set()
    const uid=JSON.stringify([origin,observations])
    if(priorRows.has(uid))return
    const seq=priorRows.size
    priorRows.add(uid)
    if(seq<4||seq>=8)return
    assert.deepEqual(graph.stats,control.stats[map.key])
    out.excludedLinks[map.key]=graph.stats.held
    sum(out.routes,{[key]:1})
    const rows=control.reports.filter(q=>q.key===key&&q.seq===seq)
    const input={origin,graph,prior}
    for(const {seed,q} of [rows.find(r=>r.seed===0),rows.find(r=>r.seed!==0)]){
      const obs=seed?perturb(observations,seed):observations
      trial(row,input,obs,seed,q,out)
      negatives(row,input,seed,out)
    }
    log(key,seq)
  },{limit:8,compileStation:fullMap,allow:k=>k!=='gangnam'})
  for(const station of ['ddp','wangsimni'])for(const mode of ['stairs','elevator']){
    const key=station+'_'+mode
    assert.equal(out.routes[key],4,'Not enough distinct walks')
    const {attempts,walks,held}=summary[station][mode]
    out.generation??={}
    out.generation[key]={attempts,walks,held}
  }
  assert.deepEqual(pins(),out.source)
  return out
}
if(process.argv.includes('--pressure-gap')){
  const result=await run(console.log)
  const url=new URL('summary.json',import.meta.url)
  const blob=JSON.stringify(result,null,2)+'\n'
  assert.ok(Buffer.byteLength(blob)<480000)
  if(existsSync(url))assert.deepEqual(JSON.parse(readFileSync(url)),result)
  else writeFileSync(url,blob,{flag:'wx'})
  console.log(result.routes,result.unsupported,Buffer.byteLength(blob))
}
