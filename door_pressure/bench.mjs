import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {loadLift} from '../lift_causal/portable.mjs'
import {efficient} from './efficient.mjs'

const base=await loadLift(readFileSync(process.argv[2]),readFileSync(process.argv[3]))
const fast=efficient(base)
const files=JSON.parse(readFileSync(0,'utf8'))
const cases=files.map(row=>{
 const keys=['acc','gyro','pressure']
 const start=Math.min(...keys.map(k=>row[k][0]?.[0]??Infinity))
 const end=Math.min(start+30,Math.max(...keys.map(k=>row[k].at(-1)?.[0]??0)))
 const pos={acc:0,gyro:0,pressure:0},frames=[]
 for(let t=Math.ceil(2*start);t<=Math.ceil(2*end);t++){
  const packet={}
  for(const key of keys){
    const i=pos[key]
    while(pos[key]<row[key].length&&row[key][pos[key]][0]<=t/2)pos[key]++
    packet[key]=row[key].slice(i,pos[key])
  }
  frames.push([t*500,packet])
 }
 return frames
})
function apply(model){
 const decisions=[]
 let evaluated=0
 const start=performance.now()
 for(const rows of cases){
  const session=model.newSession()
  for(const [ms,x] of rows)decisions.push(session.update(ms,x))
  evaluated+=session.press.scored??rows.length
 }
 return {decisions,evaluated,elapsed:performance.now()-start}
}
const initial=apply(base)
const verify=apply(fast)
assert.deepEqual(verify.decisions,initial.decisions)
assert.ok(initial.decisions.flat().length>0)
const sample={full:[],fast:[]}
for(const id of ['full','fast','fast','full','fast','full','full','fast']){
 const trial=apply(id==='full'?base:fast)
 assert.deepEqual(trial.decisions,initial.decisions)
 sample[id].push(Number(trial.elapsed.toFixed(2)))
}
console.log(JSON.stringify({node:process.version,cases:files.length,frames:initial.decisions.length,
 alarms:initial.decisions.flat().length,scored:verify.evaluated,allTimingsMatch:true,milliseconds:sample}))
