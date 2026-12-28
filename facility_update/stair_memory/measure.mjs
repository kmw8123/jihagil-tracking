import {writeFileSync} from 'node:fs'
import {replay as compare} from '../stair_recovery/measure.mjs'
import {memory} from './model.mjs'

export const replay=(log=()=>{},fresh=false)=>compare(log,fresh,memory)
if(process.argv.includes('--memory')||process.argv.includes('--repeat-memory')){
  const fresh=process.argv.includes('--repeat-memory')
  const results=await replay(console.log,fresh)
  writeFileSync(new URL(fresh?'fresh.json':'summary.json',import.meta.url),JSON.stringify(results,null,2)+'\n',{flag:'wx'})
}
