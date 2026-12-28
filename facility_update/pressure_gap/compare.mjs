import assert from 'node:assert/strict'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {make} from './model.mjs'
import {leave} from './exit.mjs'
import {score,sum} from './score.mjs'

const read=p=>readFileSync(new URL(p,import.meta.url))
const hash=p=>createHash('sha256').update(read(p)).digest('hex')
export async function compare(log=()=>{}){
  const main=JSON.parse(read('summary.json'))
  for(const [k,v] of Object.entries(main.source))assert.equal(hash(k),v)
  const ref=JSON.parse(read('../approach_graph/other.json'))
  const out={synthetic:true,fieldVerified:false,exploratory:true,
    source:Object.fromEntries(['compare.mjs','exit.mjs','summary.json'].map(p=>[p,hash(p)])),
    prefixes:0,arms:{}}
  const seen={}
  await visitCore(row=>{
    const {graph,origin,observations,map}=row
    const key=map.key+'_elevator'
    const priorRows=seen[key]??=new Set()
    const id=JSON.stringify([origin,observations])
    if(priorRows.has(id))return
    const seq=priorRows.size
    priorRows.add(id)
    if(seq<4||seq>=8)return
    const input={graph,origin,prior},target=row.events.find(e=>e.kind==='elevator'),j=target.sample
    const rows=ref.reports.filter(r=>r.key===key&&r.seq===seq)
    for(const {seed} of [rows.find(r=>!r.seed),rows.find(r=>r.seed)]){
      const obs=seed?perturb(observations,seed):observations
      const group=out.arms[seed?'drift':'clean']??={}
      const keep=stream(input,obs,make).path
      for(const n of [1,4]){
        const arms=group[n]??={gap:{},exit:{}}
        const cut=obs.map((q,i)=>i>=j&&i<j+n?{...q,pressure:null}:q)
        const path=stream(input,cut,leave)
        const prev=stream(input,cut,make)
        assert.deepEqual(path.path.slice(0,j),keep.slice(0,j))
        assert.deepEqual(path.path.slice(0,j+n),stream(input,cut.slice(0,j+n),leave).path)
        out.prefixes++
        for(const [k,res] of [['gap',prev],['exit',path]]){
          const metrics=score(row,res.path,{target,j,n})
          metrics.dead=+(res.firstLost>=0)
          sum(arms[k],metrics)
        }
      }
    }
    log(key,seq)
  },{limit:8,compileStation:fullMap,allow:(key,mode)=>key!=='gangnam'&&mode==='elevator'})
  for(const name of ['clean','drift'])for(const n of [1,4]){
    const d=out.arms[name][n]
    assert.deepEqual(d.gap,main.totals[name]['elevator_arrival_'+n].candidate)
    assert.equal(d.exit.runs,8)
  }
  return out
}
if(process.argv.includes('--pressure-exit')){
  const result=await compare(console.log),path=new URL('followup.json',import.meta.url)
  if(existsSync(path))assert.deepEqual(result,JSON.parse(read('followup.json')))
  else writeFileSync(path,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  for(const [k,v] of Object.entries(result.arms))for(const [n,d] of Object.entries(v)){
    const q=d.exit
    console.log(k,n,q.afterHit,q.target5,q.resume_two,q.falseRide,q.falseGate,q.end5,q.dead)
  }
}
