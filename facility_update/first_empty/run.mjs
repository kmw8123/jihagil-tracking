import {readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {grade} from '../terrain/measure.mjs'
import {diagnose,collect,summarize} from './explain.mjs'

const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export async function scan(){
  const baseline=read('../terrain/summary.json')
  let seed=65
  const totals={},termination={},causes={},cross={}
  const a=await visitSet(root,row=>{
    const clean=row.observations,drift=perturb(clean,seed++)
    const motion=drift.map((s,i)=>({...s,pressure:clean[i].pressure}))
    const baro=clean.map((s,i)=>({...s,pressure:drift[i].pressure}))
    const flags=[]
    for(const [cond,input] of Object.entries({clean,drift,motion,baro})){
      const key=cond+'_'+row.mode
      const {path,death,first,zero}=diagnose(row,input,prior)
      const stats=grade(row,path),gate=row.events.find(e=>e.kind==='gate')
      flags.push(+!!death)
      sum(totals,key,stats)
      sum(termination,key,{empty:+(first>=0),beforeGate:+(first>=0&&first<gate.sample),zero})
      if(['clean','drift'].includes(cond)){
        const old=baseline.stations[row.map.station][key]
        for(const [j,k] of baseline.keys.entries())if(k.endsWith('_new'))assert.equal(old[j],stats[k.slice(0,-4)])
        collect(causes[key]??={},death)
        collect(causes[cond]??={},death)
      }
    }
    const pattern=flags.join('')
    cross[pattern]=(cross[pattern]??0)+1
  },{progress:s=>{if(s.stations.visited%10===0)console.error(s.stations.visited)}})
  assert.deepEqual(a,read('../surface_set/result.json').adapter)
  assert.equal(seed,259)
  for(const key in baseline.termination){
    assert.deepEqual(termination[key],baseline.termination[key])
    assert.deepEqual(totals[key],baseline.totals[key+'_new'])
  }
  for(const v of Object.values(causes))summarize(v)
  return {synthetic:true,seedStart:65,seedEnd:seed-1,baselineMatched:true,termination,cross,causes}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const report=await scan()
  if(process.argv.includes('--check'))assert.deepEqual(report,read('result.json'))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
  console.log(JSON.stringify([report.termination,report.cross,report.causes.drift]))
}
