import {baseline,compare,save} from '../bearing/measure.mjs'
import {tracker} from '../checkpoint/model.mjs'
import {height,both} from './model.mjs'
import {read} from '../terrain/measure.mjs'
import assert from 'node:assert/strict'

export async function run(){
  const r=await compare({methods:{joint:baseline,checkpoint:tracker,height,both},log:console.log})
  const ref=read('../checkpoint/summary.json')
  for(const mode of ['normal','elevator']){
    const k='checkpoint_'+mode
    for(const q of ['totals','stop','empty'])assert.deepEqual(r[q][k],ref[q][k])
  }
  return r
}
if(process.argv.includes('--short-gap')){
  save(new URL('summary.json',import.meta.url),await run())
}
