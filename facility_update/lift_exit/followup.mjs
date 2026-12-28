import assert from 'node:assert/strict'
import {distance,vector,shift} from '../surface.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {safe} from '../approach_graph/offset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {write} from './history.mjs'
import {compile,scenes} from './scenes.mjs'
import {observe} from './run.mjs'
import {displayFallback} from './display.mjs'

const add=(o,k,n=1)=>o[k]=(o[k]??0)+n
const slot=(o,k)=>o[k]??={}

function quality(o,p,level,target){
  add(o,'all')
  const good=!p.pending&&p.floor===level,err=good?distance(p.point,target):Infinity
  add(o,'pending',+p.pending)
  add(o,'floor',+(!p.pending&&!good))
  add(o,'hit3',+(err<=3))
  add(o,'hit5',+(err<=5))
  add(o,'over5',+(good&&err>5))
}
function count(group,row,track){
  add(group,'runs')
  const tail=track.slice(row.at+1)
  for(const [idx,{q,path}] of tail.entries()){
    const variants={original:path,heading:displayFallback(path,q,false),guarded:displayFallback(path,q)}
    for(const [k,p] of Object.entries(variants)){
      const obs=slot(group,k)
      const goal=row.path[idx],good=!p.pending&&p.floor===row.level&&distance(p.point,goal)<=5
      quality(slot(obs,'ticks'),p,row.level,goal)
      if(idx===9)quality(slot(obs,'end'),p,row.level,goal)
      if(p!==path){
        assert.ok(path.pending&&!p.pending&&p.provisional)
        add(obs,'added')
        add(obs,'bad',+!good)
        add(obs,'wrongEdge',+(!row.ride||q.best.e!==row.edge))
      }else assert.equal(p.pending,path.pending)
    }
  }
}
function quickTwin(scene,probe){
  const n=scene.edge.a
  // Equivalent pair. Body walks two successive steps away from the
  // original bearing. A reversed first reading yields an out/back pair.
  const d=vector(n.point,scene.path[0])
  const walk=scene.path.map((_,i)=>shift(n.point,d,i?-2:-1))
  if(!safe(n,walk,probe))return false
  let p=n.point
  for(const [i,next] of walk.entries()){
    const measurement=vector(p,next).map(v=>i?v:-v)
    const ref=scene.data[scene.at+1+i].delta
    assert.ok(Math.hypot(...measurement.map((v,j)=>v-ref[j]))<1e-6)
    p=next
  }
  return true
}
export async function follow(){
  const results={},quick={tested:0,indistinguishable:0}
  await visitCore(({graph,map,probe})=>{
    let index=0
    const pair={}
    for(const scene of scenes({graph,probe},{})){
      const {kind,origin,data}=scene
      if(kind==='exit'||kind==='pressureOnly')index++
      if(kind==='quick'){
        add(quick,'tested')
        add(quick,'indistinguishable',+quickTwin(scene,probe))
      }
      const seed=172011+(map.key==='ddp'?0:500)+index
      for(const name of ['exact','drift']){
        const totals=slot(results,name)
        const stored=slot(pair,name)
        if(kind==='identical'){
          assert.equal(stored.data,data)
          count(slot(totals,kind),scene,stored.exit)
          count(slot(totals,'identicalFlipped'),scene,stored.firstFlipped)
          continue
        }
        const samples=name==='exact'?data.slice():perturb(data,seed)
        if(kind==='firstFlipped'){
          const j=scene.at+1
          samples[j]={...samples[j],delta:samples[j].delta.map(v=>-v)}
        }
        const t=observe({graph,prior,origin,probe},samples)
        if(kind==='exit'||kind==='firstFlipped'){
          stored.data=data
          stored[kind]=t
        }
        count(slot(totals,kind),scene,t)
      }
    }
  },{limit:1,allow:(k,m)=>k!=='gangnam'&&m==='elevator',compileStation:compile})
  return {synthetic:true,fieldVerified:false,quick,results}
}
if(process.argv.includes('--display-exit')){
  const report=await follow()
  write('display.json',report)
  console.log(report.quick)
}
