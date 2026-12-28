import assert from 'node:assert/strict'
import {writeFileSync,readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {visitCore} from './dataset.mjs'
import {contact} from '../contact/model.mjs'
import {Retrace} from '../retrace/model.mjs'
import {perturb,prior} from '../floor_bank/experiment.mjs'
import {score} from '../surface_set/run.mjs'

export function predict({map,grid,probe,origin,observations},audit){
  const t=new Retrace({map,grid,probe,origin,prior},contact)
  return observations.map(({ms,delta,pressure},i)=>{
    const r=t.step({ms,delta:delta.slice(),pressure})
    if(audit&&!t.t.beam.length)audit.firstEmpty??=i
    return r
  })
}
export async function run(){
  const scores={}
  let seed=6101
  const sessions=await visitCore(row=>{
    const {map,grid,probe,origin,observations}=row
    const stats=(scores[map.key]??={})[row.mode]={}
    assert.ok(grid.nearest(origin.point)>=0)
    for(const [k,obs] of [['clean',observations],['drift',perturb(observations,seed++)]]){
      const input={map,grid,probe,origin,observations:obs}
      const audit={}
      const out=predict(input,audit)
      const prefix=Math.floor(obs.length/2)
      assert.deepEqual(predict({...input,observations:obs.slice(0,prefix)}),out.slice(0,prefix))
      const result=stats[k]={}
      score(result,row,out)
      if(audit.firstEmpty!=null){
        const i=audit.firstEmpty
        result.emptyAtSec=i/2
        result.emptyContext=!row.truth[i]?'inTransition':!row.truth[i-1]?'landing':
          i<row.events.find(e=>e.kind==='gate').sample?'beforeGate':'afterGate'
      }
      if(result.ticks.noCabinReference){
        result.ticks.noVerticalReference=result.ticks.noCabinReference
        delete result.ticks.noCabinReference
      }
      const flights=row.events.filter(e=>e.kind!=='gate')
      const calls=out.flatMap((q,i)=>q.event&&q.event.kind!=='gate'?[{l:q.event,i}]:[])
      result.vertical=flights.length
      result.calls=calls.length
      result.correct=calls.filter(({l,i},j)=>flights[j]?.link.directionId===l.directionId&&i>=flights[j].sample).length
    }
  })
  return {synthetic:true,fieldVerified:false,seed:[6101,seed-1],sessions,scores}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const report=await run()
  if(process.argv.includes('--check'))assert.deepEqual(report,JSON.parse(readFileSync(new URL('result.json',import.meta.url))))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
  console.log(JSON.stringify(report.sessions))
}
