import {writeFileSync} from 'node:fs'
import {fullMap} from '../corridor_graph/map.mjs'
import {run} from '../corridor_graph/measure.mjs'
import {Filter} from '../corridor_graph/model.mjs'
export const withLifts=x=>new Filter(x,40,1)
export const withStairs=x=>new Filter(x,40,2)
export function experiment(name,log=()=>{}){
  const fresh=name==='other'
  const options=fresh?{offset:4,limit:4,prefix:41001}:{}
  return run(name==='lifts'?withLifts:withStairs,log,{compileStation:fullMap,...options})
}
for(const k of ['lifts','stairs','other'])if(process.argv.includes('--approach-'+k)){
  const r=await experiment(k,console.log)
  writeFileSync(new URL(k+'.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
}
