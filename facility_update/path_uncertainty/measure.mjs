import {writeFileSync} from 'node:fs'
import {Filter} from '../corridor_graph/model.mjs'
import {replay} from '../approach_graph/offset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {run} from '../corridor_graph/measure.mjs'

export const candidate=mode=>args=>new Filter(args,40,mode)
for(const [key,mode] of [['covariance',3],['projection',4],['only',5],['cap',6]]){
  if(process.argv.includes('--test-'+key)){
    const r=await replay(candidate(mode),console.log)
    writeFileSync(new URL(key+'.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  }
  if(process.argv.includes('--straight-'+key)){
    const r=await run(candidate(mode),console.log,{offset:4,limit:4,prefix:41001,compileStation:fullMap})
    writeFileSync(new URL(key+'-straight.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  }
}
