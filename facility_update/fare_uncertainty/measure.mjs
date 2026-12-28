import {compare,baseline,other,save} from '../bearing/measure.mjs'
import {tracker} from '../checkpoint/model.mjs'
import {both} from '../short_gap/model.mjs'
import {guarded} from './model.mjs'
import {read} from '../terrain/measure.mjs'
import assert from 'node:assert/strict'

export async function run(fresh=false){
  const args=fresh?{select:other,seed:8001}:{}
  const r=await compare({methods:{joint:baseline,checkpoint:tracker,both,guarded},log:console.log,...args})
  if(!fresh){
    const ref=read('../short_gap/summary.json')
    for(const method of ['joint','checkpoint','both']){
      for(const m of ['normal','elevator']){
        const k=method+'_'+m
        for(const f of ['totals','stop','empty'])assert.deepEqual(r[f][k],ref[f][k])
      }
    }
  }
  return r
}
if(process.argv.includes('--guard')){
  const fresh=process.argv.includes('--third')
  save(new URL(fresh?'third.json':'regression.json',import.meta.url),await run(fresh))
}
