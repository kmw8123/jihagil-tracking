import {writeFileSync,existsSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {sum} from '../direction_audit/run.mjs'
const get=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export function review(){
  const devices={},total={centre:{},side:{}}
  for(let i=0;i<6;i++){
    const b=get('check'+i+'.json')
    assert.equal(b.part,i)
    assert.equal(b.fieldVerified,false)
    for(const [site,r] of Object.entries(b.results))for(const kind of Object.keys(total)){
      for(const [id,score] of Object.entries(r[kind])){
        const dst=devices[site+'_'+id]??={centre:{},side:{}}
        sum(dst[kind],score)
        sum(total[kind],score)
      }
    }
  }
  const truth=get('../direction_audit/summary.json')
  assert.equal(Object.keys(devices).length,18)
  for(const k of Object.keys(total)){
    const t=total[k],v=truth.groups
    assert.equal(t.attempts,452)
    assert.equal(t.correct,v.ddp_elevator[k].after.onTime+v.wangsimni_elevator[k].after.onTime)
    assert.equal(t.attempts,t.correct+t.failures)
    const {attempts,correct,failures,...causes}=t
    assert.equal(Object.values(causes).reduce((a,b)=>a+b,0),failures)
  }
  const ordered=Object.fromEntries(Object.keys(devices).sort().map(k=>[k,devices[k]]))
  return {synthetic:true,fieldVerified:false,total,devices:ordered}
}
if(process.argv.includes('--review-lifts')){
  const p=new URL('summary.json',import.meta.url),out=review()
  if(existsSync(p))assert.deepEqual(get('summary.json'),out)
  else writeFileSync(p,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  console.log(out.total)
}
