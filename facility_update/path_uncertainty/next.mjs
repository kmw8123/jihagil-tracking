import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {record} from '../corridor_graph/measure.mjs'
import {parallel,avoid,reject} from '../approach_graph/offset.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {candidate} from './measure.mjs'
import {distance} from '../surface.mjs'

const inc=(d,o)=>{for(const [k,v] of Object.entries(o))if(Number.isFinite(v))d[k]=(d[k]??0)+v}
function sample(test,path){
  return test.truth.map((r,i)=>!!r&&!path[i].pending&&path[i].floor===r.floor&&distance(r.point,path[i].point)<=5)
}
export async function run(){
  const seen={},labels={},paired={},coverage={},negative={}
  const arms={original:withStairs,capped:candidate(6)}
  const sessions=await visitCore(row=>{
    const {origin,graph,observations,map,mode}=row
    const key=map.key+'_'+mode
    const hash=JSON.stringify([origin,observations]),set=seen[key]??=new Set()
    const count=coverage[key]??={raw:0,duplicates:0,skipped:0,selected:0,changes:0,unchanged:0,missingControl:0,gateAmbiguity:0}
    count.raw++
    if(set.has(hash)){count.duplicates++;return}
    const seq=set.size
    set.add(hash)
    if(seq<8){count.skipped++;return}
    count.selected++
    const seed=76003+seq*3+(mode==='stairs'?0:300)+(map.key==='ddp'?0:600)
    const entry=row.events.find(e=>e.kind==='gate')
    const gates=row.map.links.filter(l=>l.kind==='gate'&&!l.from.paid&&l.bankIndex===entry.bankIndex)
    const clear=gates.length===1&&gates[0].from.floor===row.truth[entry.sample-1]?.floor
    if(!clear)count.gateAmbiguity++
    for(const sign of [-1,1]){
      const side=parallel(row,sign)
      if(!side.changed){count.unchanged++;continue}
      count.changes++
      const s=seed+ +(sign===1)
      for(const [condition,test] of Object.entries({centre:row,side})){
        const samples=perturb(test.observations,s)
        const z=paired[key+'_'+condition]??={original:{},capped:{},sameHit:0,gained:0,lost:0,neither:0,runs:0}
        ++z.runs
        const pair=[]
        for(const [name,make] of Object.entries(arms)){
          const {q,path}=record(test,samples,make,null,s)
          inc(z[name],q)
          inc(z[name],{jumps:q.motion.over1_5})
          pair.push(sample(test,path))
        }
        for(let i=0;i<samples.length;i++){
          ++z[pair[0][i]?pair[1][i]?'sameHit':'lost':pair[1][i]?'gained':'neither']
        }
      }
    }
    if(clear)for(const kind of ['stop','back','parallel']){
      const test=avoid(row,kind)
      if(!test){count.missingControl++;continue}
      const g=negative[kind]??={original:{},capped:{},runs:0}
      g.runs++
      const obs=perturb(test.data,seed)
      for(const [name,make] of Object.entries(arms)){
        const {path,firstLost}=stream({origin,graph,prior},obs,make)
        inc(g[name],{...reject(test,path),dead:+(firstLost>=0)})
      }
    }
    const label=JSON.stringify([origin,observations.slice(0,entry.sample)])
    labels[label]=true
  },{limit:12,compileStation:fullMap,allow:k=>k!=='gangnam'})
  for(const q of Object.values(paired)){
    assert.equal(q.original.points,q.capped.points)
    assert.equal(q.original.hit5+q.gained-q.lost,q.capped.hit5)
    assert.equal(q.original.points,q.sameHit+q.gained+q.lost+q.neither)
  }
  return {synthetic:true,fieldVerified:false,sessions,coverage,distinctApproaches:Object.keys(labels).length,paired,negative}
}
if(process.argv.includes('--next-four')){
  const r=await run()
  writeFileSync(new URL('next.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
}
