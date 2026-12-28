import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {trace} from '../bearing/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {finish as precise,tracker as mark} from '../core_landing/model.mjs'
import {finish,flat} from './model.mjs'

export async function run(wide,log=()=>{}){
  const ref=read('../core_landing/summary.json')
  const orig=read('../core_recovery/summary.json')
  const stats={}
  let seed=6101,n=0
  const bridgeOptions={finish:wide?finish:precise,tolerance:wide ? .02 : 1e-6}
  await visitCore(row=>{
    const {map,grid,probe,origin,mode,observations}=row
    const drift=perturb(observations,seed++)
    if(!wide&&mode!=='stairs')return
    const key=map.key+'_'+mode
    const results=stats[key]={}
    const input={map,grid,probe,origin,prior}
    for(const [cond,obs] of [['clean',observations],['drift',drift]]){
      const models=wide?{both:flat,smoothed:x=>flat(x,false)}:{baseline:mark,flat}
      for(const [name,make] of Object.entries(models)){
        const {path,dead}=trace(input,obs,make)
        const g=grade(row,path),v=vertical(row,path)
        if(name==='baseline'){
          const q=ref.stats[key][cond+'_marked']
          assert.equal(g.hit5,q.hit5)
          assert.equal(v.correct,q.correct)
        }
        const old=orig.byMap[key][cond+(name==='smoothed'?'_continuous':'_raw')]
        assert.equal(path.length,old.points)
        results[cond+'_'+name]={before5:old.hit5,hit3:g.hit3,hit5:g.hit5,points:path.length,missed:g.missed,
          horizontal:g.wrongXY,floor:g.wrongFloor,both:g.both,absent:g.noCabinReference,
          dead,gate:g.gate,gateEarly:g.gateEarly,end5:g.end5,...v,all:+(g.gateEnd&&v.complete)}
        const cut=Math.floor(path.length/2)
        assert.deepEqual(trace(input,obs.slice(0,cut),make).path,path.slice(0,cut))
        n++
      }
    }
    log(key)
  },{bridgeOptions})
  assert.equal(n,wide?20:8)
  return {synthetic:true,fieldVerified:false,checks:n,stats}
}
if(process.argv.includes('--wide')||process.argv.includes('--narrow')){
  const wide=process.argv.includes('--wide')
  const r=await run(wide,console.log)
  writeFileSync(new URL(wide?'wide.json':'narrow.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  for(const [k,s] of Object.entries(r.stats))for(const [j,x] of Object.entries(s))
    console.log(k,j,x.before5,x.hit5,x.end5,x.correct,x.all,x.dead)
}
