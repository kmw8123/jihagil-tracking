import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {trace} from '../bearing/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {continuous} from '../core_recovery/model.mjs'
import {finish,tracker} from './model.mjs'

export async function run(){
  const ref=read('../core_recovery/summary.json')
  const stats={}
  let round=0,max=0,n=0,seed=6101
  const bridgeOptions={finish,inspectRound:v=>{round++;max=Math.max(max,v)}}
  await visitCore(row=>{
    const {map,grid,probe,origin,mode,observations}=row
    const drift=perturb(observations,seed++)
    if(mode!=='stairs')return
    const key=map.key+'_'+mode
    const results=stats[key]={}
    const input={map,grid,probe,origin,prior}
    for(const [cond,obs] of [['clean',observations],['drift',drift]]){
      for(const [name,make] of Object.entries({fixed:x=>continuous(x,true),marked:tracker,smoothed:x=>tracker(x,false)})){
        round=max=0
        const {path,dead}=trace(input,obs,make)
        const g=grade(row,path),v=vertical(row,path)
        const old=ref.byMap[key][cond+(name==='smoothed'?'_continuous':'_raw')]
        assert.equal(path.length,old.points)
        results[cond+'_'+name]={before5:old.hit5,hit3:g.hit3,hit5:g.hit5,points:path.length,missed:g.missed,
          dead,gate:g.gate,gateEarly:g.gateEarly,roundTrips:round,maxGapFraction:max,
          end5:g.end5,...v,all:+(g.gateEnd&&v.complete)}
        const cut=Math.floor(path.length/2)
        assert.deepEqual(trace(input,obs.slice(0,cut),make).path,path.slice(0,cut))
        n++
      }
    }
  },{bridgeOptions})
  assert.equal(n,12)
  return {synthetic:true,fieldVerified:false,checks:n,stats}
}
if(process.argv.includes('--land')){
  const r=await run()
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  for(const [k,s] of Object.entries(r.stats))for(const [j,x] of Object.entries(s))
    console.log(k,j,x.before5,x.hit5,x.end5,x.correct,x.all,x.roundTrips,x.maxGapFraction)
}
