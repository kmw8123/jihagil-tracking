import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {finish,tracker} from '../core_landing/model.mjs'
import {flat} from './model.mjs'
import {distance} from '../surface.mjs'

const ref=read('../flat_exit/narrow.json')
let seed=6101
const summary={synthetic:true,fieldVerified:false,stats:{}}
await visitCore(row=>{
  const {map,grid,probe,origin,mode,observations}=row
  const drift=perturb(observations,seed++)
  if(mode!=='stairs')return
  const stat=summary.stats[map.key]={}
  const input={map,grid,probe,origin,prior}
  for(const [cond,obs] of [['clean',observations],['drift',drift]]){
    const a=tracker(input),b=flat(input)
    const log=[[],[]],paths=[[],[]]
    for(const o of obs){
      for(const [j,x] of [a,b].entries()){
        const r=x.step({...o,delta:o.delta.slice()})
        const beam=x.t.beam
        paths[j].push(r)
        const leading=beam[0]
        log[j].push({alive:beam.length,riding:beam.filter(t=>grid.progress(t.w.i)!=null).length,
          bestOnStair:!!leading&&grid.progress(leading.w.i)!=null,
          floor:leading?.level,point:leading?.w.point,dh:leading?x.t.h.at(-1)-leading.w.point[1]:null})
      }
    }
    const result=stat[cond]={}
    const i=log[0].findIndex((s,i)=>{
      const t=log[1][i]
      return s.alive!==t.alive||s.riding!==t.riding||s.floor!==t.floor||s.point&&t.point&&distance(s.point,t.point)>1e-5
    })
    const first=row.events.find(e=>e.kind==='stairs').sample
    let entry=first-1
    while(!row.truth[entry])entry--
    result.firstDifferent=i
    result.firstRise=entry+1
    result.firstLanding=first
    for(const [j,name] of ['baseline','flat'].entries()){
      const g=grade(row,paths[j])
      assert.equal(g.hit5,ref.stats[map.key+'_stairs'][cond+'_'+name].hit5)
      const v=log[j],s=v[i]
      const hit=paths[j].findIndex(x=>x.event?.kind==='stairs')
      result[name]={hit5:g.hit5,firstRide:v.findIndex(x=>x.riding),firstBestRide:v.findIndex(x=>x.bestOnStair),
        firstStairCall:hit,empty:v.findIndex(x=>!x.alive),ridingAtChange:s?.riding,aliveAtChange:s?.alive,
        verticalErrorAtChange:s?.dh==null?null:Math.round(s.dh*1000)/1000,
        beforeRiseHits:paths[j].filter((x,k)=>k<=entry&&row.truth[k]&&
          !x.pending&&x.floor===row.truth[k].floor&&distance(x.point,row.truth[k].point)<=5).length}
    }
  }
},{bridgeOptions:{finish}})
console.log(JSON.stringify(summary.stats))
if(process.argv.includes('--save'))writeFileSync(new URL('diagnosis.json',import.meta.url),JSON.stringify(summary,null,2)+'\n',{flag:'wx'})
