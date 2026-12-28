import {writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {visitSet} from '../surface_set/adapter.mjs'
import {root} from '../surface_set/run.mjs'
import {grade,read} from '../terrain/measure.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {sample} from '../next_paths/measure.mjs'
import {explain} from '../next_paths/diagnose.mjs'
import {Watch,terminal,recovery,errors,inc,mark,finish} from './inspect.mjs'

const band=n=>n<0?'before':n===0?'at':'after'
export async function audit(){
  const ref=read('../next_paths/summary.json'),diagnosis=read('../next_paths/diagnosis.json')
  const totals={},causes={},end={},early=[],empty={},distress={},context={}
  const active={},retrace={},direct={},control={},pair={},distributions={}
  let i=0,block=[],deaths=0
  await visitSet(root,row=>{block.push(row)},{perMode:5,progress:q=>{
    for(const row of sample(block)){
      const {grid,map,probe,origin,mode,events,truth}=row
      const obs=perturb(row.observations,4001+i++)
      const t=new Watch({grid,map,probe,origin,prior})
      const gate=events.find(e=>e.kind==='gate').sample
      const r=causes[mode]??={},path=[]
      let first=-1
      for(const [index,s] of obs.entries()){
        const v=t.step(s),reason=explain(t,v)
        if(reason==='empty'&&first<0){
          deaths++
          first=index
          inc(empty,band(index-gate))
          const location=truth[index],lastRef=truth[index-1]
          const kind=!location?'cabin':!lastRef?'startOrLanding':
            location.floor!==lastRef.floor?'level':
            Math.abs(location.point[1]-lastRef.point[1])>.005?'slope':'flat'
          inc(context,kind)
          const h=t.failed
          assert.ok(h?.length&&h.length<=8)
          const key=terminal(grid,h.at(-1),active,kind)
          const why=recovery(h,prior,retrace,!!t.stats.multi)
          mark(pair,'joint',key+'/'+why)
          mark(pair,'mode',mode+'/'+key)
          mark(pair,'gate',band(index-gate)+'/'+key)
          mark(pair,'previousSuccesses',t.stats.restarts)
          errors(row,obs,path,index,h.at(-1),direct)
          errors(row,obs,path,index,h.at(-1),distributions[key]??={})
        }
        if(v.event?.kind==='gate'&&index<gate){
          const p=truth[index],link=events.find(e=>e.kind==='gate')
          early.push({station:map.station,mode,seconds:(gate-index)/2,
            sameEntry:v.event.bankIndex===link.bankIndex,paidTruth:p?.paid??null,
            errorBand:p?Math.ceil(Math.hypot(p.point[0]-v.point[0],p.point[2]-v.point[2])):null,
            replayedEarlier:t.stats.restarts>0})
        }
        if(truth[index]){
          inc(r,reason)
          if(v.pending)inc(distress,band(index-gate))
        }
        if(index+1===obs.length)inc(end,reason)
        path.push(v)
      }
      for(const [k,n] of Object.entries(t.stats))inc(control,k,n)
      sum(totals,'joint_'+mode,grade(row,path))
    }
    if(q.stations.visited%10===0)console.error(q.stations.visited,i)
    block=[]
  }})
  for(const [k,s] of Object.entries(totals))assert.deepEqual(s,ref.totals[k])
  assert.deepEqual({synthetic:true,fieldVerified:false,walks:i,causes,end,early,empty,distress,context},diagnosis)
  assert.equal(i,193);assert.equal(deaths,163)
  assert.equal(control.empty,deaths)
  finish(direct)
  for(const s of Object.values(distributions))finish(s)
  return {synthetic:true,fieldVerified:false,matched:true,walks:i,deaths,seed:[4001,4000+i],
    control,empty,context,active,retrace,pair,direct,distributions}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const d=await audit()
  if(process.argv.includes('--check'))assert.deepEqual(d,read('../depletion/result.json'))
  else writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(d,null,2)+'\n')
  const {distributions,...summary}=d
  console.log(JSON.stringify(summary))
}
