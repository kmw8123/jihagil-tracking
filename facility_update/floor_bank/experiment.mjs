import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {performance} from 'node:perf_hooks'
import assert from 'node:assert/strict'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk} from '../route_evidence/stream.mjs'
import {materials} from '../floor_labels/source.mjs'
import {candidate} from '../floor_labels/model.mjs'
import {observations as city} from '../consensus/city.mjs'
import {distance,vector} from '../surface.mjs'
import {bank} from './bank.mjs'
export const prior=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url))).prior
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const height=p=>-8434.5*Math.log(p/1000)
function rng(seed){
  const uniform=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)+.5)/4294967296
  return ()=>Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform())
}
export function perturb(rows,seed){
  const noise=rng(seed)
  let a=0,k=0
  return rows.map(({ms,delta:[x,z],pressure})=>{
    a=.8*a+.6*prior.angle_rad*noise()
    k=.8*k+.6*prior.speed_log*noise()
    const c=Math.exp(k)*Math.cos(a),s=Math.exp(k)*Math.sin(a)
    return {ms,delta:[x*c-z*s,z*c+x*s],pressure:pressure*Math.exp(-.1*noise()/8434.5)}
  })
}
function split(s){
  const observations=[],reference=[]
  const add=(delta,pressure,idx)=>{
    observations.push({ms:observations.length*500,pressure,delta})
    reference.push(idx)
  }
  for(const [i,r] of s.observations.entries()){
    if(Math.hypot(...r.delta)>0){
      const half=r.delta.map(v=>v/2)
      add(half,Math.sqrt(r.pressure*s.observations[i-1].pressure),null)
      add(half,r.pressure,s.reference[i])
    }else add(r.delta,r.pressure,s.reference[i])
  }
  return {...s,observations,reference}
}
function reverse(t){
  const walk=t.walk.slice().reverse(),grid=t.grid
  let w=walk[0]
  for(const p of walk.slice(1)){
    const v=vector(w.point,p.point)
    w=grid.walk(w,...v,Math.hypot(...v))
    assert.ok(w.i===p.i && w.paid===p.paid && !w.transferred && distance(p.point,w.point)<.001)
  }
  const gate=walk.findIndex(p=>p.paid<0)
  assert.ok(gate>0)
  return {...t,walk,gate}
}
function run(Type,t,s,times){
  const filter=new Type(t.map,s.origin,prior,t.probe)
  return s.observations.map(({ms,delta,pressure},i)=>{
    assert.equal(ms,i*500)
    const obs={ms,delta:delta.slice(),pressure}
    const a=performance.now()
    const r=filter.step(obs)
    if(times)times.push(performance.now()-a)
    return r
  })
}
function grade(t,s,track){
  const first=s.reference.findIndex(i=>i!==null&&i>=t.gate)
  const gate=Math.max(t.walk[t.gate-1].paid,t.walk[t.gate].paid)
  const goal=t.walk.at(-1)
  const gates=track.flatMap((p,i)=>p.event?.kind==='gate'?[{link:p.event,i}]:[])
  const last=track.at(-1), early=gates.some(x=>x.i<first)
  const event=gates.length===1&&!early&&gates[0].link.bankIndex===gate &&
    gates[0].link.to.paid===(goal.paid>=0)
  const ok=(point,b)=>!point.pending&&point.floor===t.grid.floor(b.i)&&distance(point.point,b.point)<=5
  const end5=ok(last,goal)
  let ticks=0,within=0
  for(const [i,q] of track.entries()){
    if(s.reference[i]===null)continue
    ticks++;within+=+ok(q,t.walk[s.reference[i]])
  }
  return {cases:1,pass:+(end5&&event&&last.paid===(goal.paid>=0)),pending:+!!last.pending,
    early:+early,gate:+event,end5:+end5,ticks,within}
}
function sum(obj,k,metrics){
  const q=obj[k]??={}
  for(const [key,v] of Object.entries(metrics))q[key]=(q[key]??0)+v
}
function timing(a){
  a.sort((u,v)=>u-v)
  const round=v=>Math.round(v*1000)/1000
  return {n:a.length,meanMs:round(a.reduce((s,v)=>s+v,0)/a.length),
    p95Ms:round(a[Math.floor(.95*a.length)]),maxMs:round(a.at(-1))}
}
export {split,run,reverse,grade,sum,timing}
export async function experiment(){
  const result={development:true,measured:false,totals:{},station:{},negative:{},processing:{}}
  const times={single:[],multiple:[]}
  await audit(root,t=>{
    const cert=materials(root,t.grid,t.map)
    const types={single:candidate(t.grid,cert),multiple:bank(t.grid,cert)}
    const station=result.station[t.map.station]={}
    const s=adaptWalk(t)
    function trial(label,t,s){
      for(const [name,T] of Object.entries(types)){
        const track=run(T,t,s,times[name])
        const scored=grade(t,s,track),key=label+'_'+name
        sum(station,key,scored);sum(result.totals,key,scored)
        if(name==='multiple' && label==='clean'){
          const start=s.observations.slice(0,Math.floor(track.length/2))
          assert.ok(JSON.stringify(run(T,t,{...s,observations:start}))===JSON.stringify(track.slice(0,start.length)))
        }
      }
    }
    const drift=city({truth:s.observations.map(r=>({step:r.delta,h:height(r.pressure)}))},'drift')
    trial('clean',t,s)
    trial('drift',t,{...s,observations:drift})
    for(let seed=1;seed<=8;seed++)trial('independent',t,{...s,observations:perturb(s.observations,seed)})
    for(let seed=9;seed<=16;seed++)trial('additional',t,{...s,observations:perturb(s.observations,seed)})
    trial('split',t,split(s))
    if(t.map.station==='st-1019'){
      const back=reverse(t)
      trial('reverse',back,adaptWalk(back))
    }
    const at=s.reference.findIndex(i=>i!==null&&i>=t.gate)
    const before=s.observations.slice(0,at)
    for(let i=0;i<12;i++)before.push({ms:500*before.length,delta:[0,0],pressure:before.at(-1).pressure})
    for(const [label,signals] of Object.entries({before,
       missing:s.observations.map(o=>({...o,pressure:null})),
       inverted:s.observations.map(o=>({...o,pressure:1e6/o.pressure})),
       flat:s.observations.map(o=>({...o,pressure:1000}))})){
      for(const [name,T] of Object.entries(types)){
        const track=run(T,t,{...s,observations:signals})
        sum(result.negative,label+'_'+name,{n:1,gate:+track.some(q=>q.event?.kind==='gate'),
          level:+track.some(q=>q.movement||q.event&&q.event.kind!=='gate')})
      }
    }
  })
  for(const [k,v] of Object.entries(times))result.processing[k]=timing(v)
  return result
}
if(process.argv.includes('--aggregate')){
  const r=await experiment()
  writeFileSync(new URL('./scores.json',import.meta.url),JSON.stringify(r,null,2)+'\n')
  console.log(JSON.stringify(r.totals),JSON.stringify(r.negative),JSON.stringify(r.processing))
}
