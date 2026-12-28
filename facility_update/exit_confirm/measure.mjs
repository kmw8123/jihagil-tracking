import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {root,predict} from '../surface_set/run.mjs'
import {visitSet} from '../surface_set/adapter.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {grade,paired,read} from '../terrain/measure.mjs'
import {replay} from './model.mjs'

export async function measure(notify=()=>{}){
  const ref=read('../terrain/summary.json')
  const totals={},comparison={},stations={}
  const keys=['points','hit3','hit5','missed','gateEarly','rideEarly','gate','ordered','end5','fullEnd']
  let count=0,checks=0
  const adapter=await visitSet(root,row=>{
    const {map,grid,probe,origin,mode}=row
    const station=stations[map.station]??={}
    for(const [group,seed] of [['clean',0],['drift',65+count],['separate',1001+count]]){
      const observations=seed?perturb(row.observations,seed):row.observations
      const input={map,grid,probe,origin,observations,prior}
      const {raw,confirmed}=replay(input)
      const course=replay(input,true).confirmed
      const priorPath=predict(input,false)
      const choice={base:priorPath,raw,confirmed,course}
      const k=group+'_'+mode
      if(count%20===0){
        const n=Math.floor(observations.length/2)
        const cut={...input,observations:observations.slice(0,n)}
        assert.deepEqual(replay(cut).confirmed,confirmed.slice(0,n))
        assert.deepEqual(replay(cut,true).confirmed,course.slice(0,n))
        checks+=2
      }
      for(const [name,path] of Object.entries(choice)){
        const metrics=grade(row,path)
        sum(totals,k+'_'+name,metrics)
        if(name==='confirmed'||name==='course'){
          station[k+'_'+name]=keys.map(f=>metrics[f])
          sum(comparison,k+'_'+name,paired(row.truth,raw,path))
        }
      }
    }
    count++
  },{progress:q=>{if(q.stations.visited%10===0)notify(q.stations.visited)}})
  assert.deepEqual(adapter,read('../surface_set/result.json').adapter)
  for(const [k,r] of Object.entries(ref.totals))assert.deepEqual(totals[k.replace('_old','_base').replace('_new','_raw')],r)
  assert.equal(count,194)
  return {synthetic:true,fieldVerified:false,checks,keys,totals,comparison,stations}
}

if(process.argv.includes('--confirm')){
  const result=await measure(n=>console.log('stations',n))
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  for(const [k,v] of Object.entries(result.totals))console.log(k,v.hit5,v.gateEarly,v.rideEarly,v.ordered,v.fullEnd)
}
