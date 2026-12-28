import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {grade,read,paired} from '../terrain/measure.mjs'
import {prior,perturb,sum} from '../floor_bank/experiment.mjs'
import {replay as baseline} from '../exit_confirm/model.mjs'
import {replay} from './model.mjs'

export async function run(log=()=>{}){
  const ref=read('../exit_confirm/summary.json')
  let i=0,checks=0
  const totals={},control={},comparison={},events={}
  const adapter=await visitSet(root,row=>{
    const {map,grid,probe,origin}=row
    for(const [cond,seed] of [['clean',0],['drift',65+i],['separate',1001+i]]){
      const observations=seed?perturb(row.observations,seed):row.observations
      const input={map,grid,probe,origin,prior,observations}
      const prev=baseline(input,true).confirmed
      const {path,stats}=replay(input)
      const name=cond+'_'+row.mode
      const a=grade(row,prev),b=grade(row,path)
      const d=paired(row.truth,prev,path)
      assert.equal(a.hit5+d.gained-d.lost,b.hit5)
      const start=path.findIndex((q,n)=>!prev[n]||q.pending!==prev[n].pending||
        q.event?.directionId!==prev[n].event?.directionId)
      if(!stats.restarts)assert.deepEqual(path,prev)
      if(i%25===0||checks<2&&start>0){
        const n=start>0?Math.min(start+6,path.length-1):Math.floor(path.length/2)
        assert.deepEqual(replay({...input,observations:observations.slice(0,n)}).path,path.slice(0,n))
        checks++
      }
      sum(totals,name,b);sum(control,name,a)
      sum(events,name,{...stats,walksRecovered:+!!stats.restarts})
      sum(comparison,name,{...d,improved:+(b.hit5>a.hit5),worse:+(b.hit5<a.hit5)})
    }
    i++
  },{progress:q=>{if(q.stations.visited%10===0)log(q.stations.visited)}})
  for(const [k,item] of Object.entries(control))assert.deepEqual(item,ref.totals[k+'_course'])
  assert.deepEqual(adapter,read('../surface_set/result.json').adapter)
  return {synthetic:true,fieldVerified:false,count:i,checks,totals,control,events,comparison}
}
if(process.argv.includes('--retrace')){
  const d=await run(n=>console.log(n))
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(d,null,2)+'\n',{flag:'wx'})
  for(const [k,r] of Object.entries(d.totals))console.log(k,r.hit5,r.gateEarly,r.rideEarly,r.fullEnd,d.events[k])
}
