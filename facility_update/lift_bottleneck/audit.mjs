import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {turn} from '../corridor_turn/model.mjs'
import {distance} from '../surface.mjs'
import {read,sum,pins} from '../direction_audit/run.mjs'

export function classify(start,end,lost,near,acted,earlier){
  if(lost>=0&&lost<=start)return lost<=start-20?'lostOver10sBefore':'lostWithin10sBefore'
  if(earlier)return 'premature'
  if(!acted)return !Number.isFinite(near)?'wrongFloorOrZone':near>5?'over5mAtEntry':
    near>1.5?'over1_5mAtEntry':'nearWithoutRide'
  if(lost>=0&&lost<end)return 'lostInCabin'
  if(lost===end)return 'lostOnExit'
  if(lost>=0&&lost<=end+10)return 'lostAfterExit'
  return 'notConfirmed'
}
function replay(input,samples){
  const t=turn(input)
  // Store here only temporary diagnostic states, never passed to the estimator.
  const seen=[],events=[]
  let lost=-1
  for(const [i,{ms,delta,pressure}] of samples.entries()){
    const r=t.step({ms,delta,pressure})
    if(lost<0&&!t.beam.length)lost=i
    if(r.event?.kind==='elevator')events.push({at:i,id:r.event.directionId})
    seen.push(t.beam.map(v=>({id:v.lift?.e.link.directionId,point:v.point,paid:v.paid,floor:v.floor})))
  }
  return {seen,events,lost}
}
export function explain({seen,events,lost},row,table,ids){
  const matched=new Set()
  for(const e of row.events){
    if(e.kind!=='elevator')continue
    const key=e.link.directionId
    let start=e.sample-1
    while(start>0&&!row.truth[start])start--
    const target=e.link.from
    const k=events.findIndex(({id,at},i)=>!matched.has(i)&&id===key&&at>=e.sample&&at<=e.sample+10)
    const q=table[ids.get(key)]??={attempts:0,correct:0,failures:0}
    ++q.attempts
    if(k>=0){matched.add(k);++q.correct;continue}
    ++q.failures
    const near=Math.min(...seen[start].filter(v=>v.floor===target.floor&&v.paid===target.paid)
      .map(v=>distance(v.point,target.point)))
    const acted=seen.slice(start+1,e.sample+1).some(s=>s.some(v=>v.id===key))
    const earlier=events.some(({id,at})=>id===key&&at>start&&at<e.sample)
    const reason=classify(start,e.sample,lost,near,acted,earlier)
    sum(q,{[reason]:1})
  }
}
export async function collect(i){
  const src=read('batch'+i+'.json')
  assert.deepEqual(src.source,pins())
  const ids={},seen={},results={}
  let seqAll=0
  await visitCore(row=>{
    const {origin,mode,observations,map,graph}=row
    const key=map.key+'_'+mode,id=ids[key]??=new Map()
    const token=JSON.stringify([origin,observations]),lst=seen[key]??=new Set()
    const seq=lst.size
    lst.add(token)
    if(lst.size===seq)return
    for(const e of row.events)if(e.link&&!id.has(e.link.directionId))id.set(e.link.directionId,'v'+id.size)
    if(seqAll++%6!==i||mode!=='elevator')return
    const d=results[key]??={centre:{},side:{}}
    const seed=193101+seq+1000+(map.key==='ddp'?2000:0)
    for(const [k,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const output=replay({origin,graph,prior},perturb(r.observations,seed))
      explain(output,r,d[k],id)
    }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(seqAll,281)
  for(const [k,conditions] of Object.entries(results))for(const [kind,records] of Object.entries(conditions)){
    const ref=src.groups[k][kind].after.devices
    assert.equal(Object.keys(records).length,Object.keys(ref).length)
    for(const [slot,u] of Object.entries(records)){
      const v=ref[slot].total
      assert.equal(v.rides,u.attempts)
      assert.equal(v.onTime,u.correct)
      assert.equal(v.priorLoss,(u.lostOver10sBefore??0)+(u.lostWithin10sBefore??0))
    }
  }
  return {results,synthetic:true,fieldVerified:false,part:i}
}
const arg=process.argv.find(v=>v.startsWith('--lift-part='))
if(arg){
  const n=Number(arg.slice(12))
  assert.ok(Number.isInteger(n)&&n>=0&&n<6)
  const result=await collect(n)
  writeFileSync(new URL('check'+n+'.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log(n,'matched')
}
