import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {compile,fullMap} from './map.mjs'
import {distance} from '../surface.mjs'

const counts={}
function audit(c,api,map,probe){
  const before=compile(c,api,map,probe),after=fullMap(c,api,map,probe)
  const row=counts[map.key]={count:0,before:before.stats.kept.walk,after:after.stats.kept.walk}
  for(const s of c.engine.spans){
    if(s.link.kind!=='walk'||s.from.floor!==s.to.floor)continue
    for(let j=1;j<s.points.length;j++){
      const [a,b]=s.points.slice(j-1,j+1)
      if(distance(a,b)>60)row.count+=s.link.oneWay?1:2
    }
  }
  assert.equal(row.after-row.before,row.count)
  return after
}
const sessions=await visitCore(()=>{},{limit:8,compileStation:audit,allow:k=>k!=='gangnam'})
console.log(JSON.stringify({counts,sessions},null,2))
