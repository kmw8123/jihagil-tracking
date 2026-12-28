import {baseline,compare,save} from '../bearing/measure.mjs'
import {tracker as lift} from '../lift_anchor/model.mjs'
import {tracker} from './model.mjs'
export function run(){
  return compare({methods:{joint:baseline,lift,checkpoint:tracker},log:console.log})
}
if(process.argv.includes('--checkpoint')){
  const r=await run()
  save(new URL('summary.json',import.meta.url),r)
}
