import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {run} from '../parallel_motion/measure.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {either,turn} from './model.mjs'

const options={original:withStairs,either,turn}
function runner(input,obs,check=false){
  const rows={}
  for(const [k,make] of Object.entries(options)){
    const t=make(input)
    const s=rows[k]={first:-1,path:[]}
    for(const [i,{ms,delta,pressure}] of obs.entries()){
      s.path.push(t.step({ms,delta,pressure}))
      if(s.first<0&&!t.beam.length)s.first=i
    }
    if(check){
      const p=make(input)
      for(let i=0;i<Math.floor(obs.length/2);i++)assert.deepEqual(p.step(obs[i]),s.path[i])
    }
  }
  return rows
}
export async function trial(name,from,prefix,ref){
  const r=await run({from,prefix,compare:false,runner,labelsOfArms:Object.keys(options)})
  if(ref){
    const prev=JSON.parse(readFileSync(new URL('../parallel_motion/'+name+'.json',import.meta.url)))
    assert.deepEqual(r.coverage,prev.coverage)
    for(const group of ['summary','negative'])for(const [k,v] of Object.entries(prev[group]))
      assert.deepEqual(r[group][k].original,v.original)
    r.pairedOriginal=true
  }
  writeFileSync(new URL(name+'.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
}
for(const [name,n,seed] of [['paired',8,76003],['additional',12,88111]])if(process.argv.includes('--turn-'+name))await trial(name,n,seed,true)
