import {writeFileSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {parallel,avoid,reject} from '../approach_graph/offset.mjs'
import {distance} from '../surface.mjs'
import {Coupled} from './model.mjs'
import {grade,paired} from '../terrain/measure.mjs'
import {individual} from '../stair_pair/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {checkMotion} from '../stair_recovery/measure.mjs'
const inc=(d,o)=>{for(const [k,v] of Object.entries(o))if(Number.isFinite(v))d[k]=(d[k]??0)+v}
const ver='original'
const names=['original','capped','relay','guarded']
const scores=labels=>Object.fromEntries(labels.map(n=>[n,{}]))
const hit=(s,r)=>!!r&&!s.pending&&s.floor===r.floor&&distance(s.point,r.point)<=5

// Consume each pair of filters exactly once. Neither reducer can look ahead.
export function all(input,obs,check=false){
  const a=new Coupled(input),b=new Coupled(input,true)
  const independent=check?new Coupled(input,true):null
  const rows=names.map(()=>({path:[],first:-1}))
  for(const [i,{ms,pressure,delta}] of obs.entries()){
    const x={ms,pressure,delta}
    const current=a.filters.map(f=>f.step(x)),alive=a.filters.map(f=>!!f.beam.length)
    const outputs=[...current,a.choose(x,current,alive),b.choose(x,current,alive)]
    if(check)assert.deepEqual(outputs[3],independent.step(x))
    for(const [j,y] of outputs.entries()){
      const k=j<2?j:+(j===2?a:b).switched
      if(!alive[k]&&rows[j].first<0)rows[j].first=i
      rows[j].path.push(y)
    }
  }
  rows[2].stats=a.stats
  rows[3].stats=b.stats
  return Object.fromEntries(rows.map((x,i)=>[names[i],x]))
}
function measure(row,s){
  const {first,path}=s
  const g=grade(row,path),v=vertical(row,path)
  let recovery=-1
  if(first>=0)recovery=path.findIndex((r,i)=>i>=first&&hit(r,row.truth[i]))
  const gate=path.findIndex(r=>r.event?.kind==='gate')
  const lag=gate>=0?gate-row.events.find(e=>e.kind==='gate').sample:null
  const dt=checkMotion(path)
  return {points:path.length,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,
    wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,gate:g.gate,gateEarly:g.gateEarly,gateWrong:g.gateWrong,
    end5:g.end5,dead:+(first>=0),...v,...individual(row.events,path),all:+(g.gateEnd&&v.complete),jumps:dt.over1_5,
    recovered:+(recovery>=0),recovered5:+(recovery>=0&&recovery-first<=10),gateLate:+(lag!==null&&lag>10),
    gateOnTime:+(g.gate&&lag>=0&&lag<=10),...s.stats}
}

export async function run({from=8,prefix=76003,limit=4,compare=true,runner=all,labelsOfArms=names}={}){
  const seen={},labels=new Set(),summary={},coverage={},negative={}
  const control=compare?JSON.parse(readFileSync(new URL('../path_uncertainty/next.json',import.meta.url))):null
  const sessions=await visitCore(row=>{
    const {origin,graph,observations,map,mode,probe}=row
    const input={origin,graph,prior,probe}
    const key=map.key+'_'+mode
    const hash=JSON.stringify([origin,observations]),set=seen[key]??=new Set()
    const count=coverage[key]??={raw:0,duplicates:0,skipped:0,selected:0,changes:0,unchanged:0,missingControl:0,gateAmbiguity:0}
    count.raw++
    if(set.has(hash)){count.duplicates++;return}
    const seq=set.size
    set.add(hash)
    if(seq<from){count.skipped++;return}
    count.selected++
    const seed=prefix+seq*3+(mode==='stairs'?0:300)+(map.key==='ddp'?0:600)
    const event=row.events.find(e=>e.kind==='gate')
    const gates=row.map.links.filter(l=>l.kind==='gate'&&!l.from.paid&&l.bankIndex===event.bankIndex)
    const clear=gates.length===1&&gates[0].from.floor===row.truth[event.sample-1]?.floor
    if(!clear)count.gateAmbiguity++
    labels.add(JSON.stringify([origin,observations.slice(0,event.sample)]))
    for(const sign of [-1,1]){
      const side=parallel(row,sign)
      if(!side.changed){count.unchanged++;continue}
      count.changes++
      const s=seed+ +(sign===1)
      for(const [condition,test] of Object.entries({centre:row,side})){
        const samples=perturb(test.observations,s)
        const z=summary[key+'_'+condition]??={...scores(labelsOfArms),runs:0}
        ++z.runs
        const arms=runner(input,samples,z.runs===1)
        for(const [name,res] of Object.entries(arms)){
          const values=measure(test,res)
          const pair=paired(test.truth,arms[ver].path,res.path)
          assert.equal(pair.gained-pair.lost,values.hit5-grade(test,arms[ver].path).hit5)
          const t=z[name]
          inc(t,{...values,...pair,improved:+(pair.gained>pair.lost),worse:+(pair.gained<pair.lost)})
        }
      }
    }
    if(clear)for(const kind of ['stop','back','parallel']){
      const test=avoid(row,kind)
      if(!test){count.missingControl++;continue}
      const g=negative[kind]??={...scores(labelsOfArms),runs:0}
      g.runs++
      const obs=perturb(test.data,seed)
      const arms=runner(input,obs)
      for(const [name,{path,first,stats}] of Object.entries(arms))inc(g[name],{...reject(test,path),dead:+(first>=0),...stats})
    }
    console.log(key,seq)
  },{limit:from+limit,compileStation:fullMap,allow:k=>k!=='gangnam'})
  if(control){
    assert.deepEqual(coverage,control.coverage)
    assert.equal(labels.size,control.distinctApproaches)
    for(const [k,v] of Object.entries(control.paired))for(const n of names.slice(0,2)){
      for(const [field,expected] of Object.entries(v[n]))assert.equal(summary[k][n][field],expected,k+' '+n+' '+field)
    }
    for(const [k,v] of Object.entries(control.negative))for(const n of names.slice(0,2))assert.deepEqual(negative[k][n],v[n])
  }
  return {synthetic:true,fieldVerified:false,from,prefix,limit,compare,coverage,distinctApproaches:labels.size,summary,negative,sessions}
}

for(const [name,args] of Object.entries({paired:{},additional:{from:12,prefix:88111,limit:4,compare:false}})){
  if(process.argv.includes('--motion-'+name)){
    const r=await run(args)
    writeFileSync(new URL(name+'.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  }
}
