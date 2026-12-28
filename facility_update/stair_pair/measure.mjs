import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {read,grade} from '../terrain/measure.mjs'
import {trace} from '../bearing/measure.mjs'
import {vertical} from '../core_recovery/measure.mjs'
import {finish} from '../core_landing/model.mjs'
import {flat} from '../flat_exit/model.mjs'
import {pair,projected} from './model.mjs'
import {distance} from '../surface.mjs'

export function individual(events,path){
  const found=new Set()
  let correct5s=0,unmatched=0
  for(const [i,q] of path.entries()){
    if(!q.event||q.event.kind==='gate')continue
    const j=events.findIndex((e,k)=>!found.has(k)&&e.kind===q.event.kind&&
      e.link.directionId===q.event.directionId&&i>=e.sample&&i-e.sample<=10)
    if(j<0)unmatched++
    else {found.add(j);correct5s++}
  }
  return {correct5s,unmatched}
}

export function returnCase(row){
  const {observations:obs,truth,events,map}=row
  const event=events.find(e=>e.kind==='stairs'),l=event.link
  const rev=map.links.some(k=>k.kind==='stairs'&&k.id===l.id&&k.from.floor===l.to.floor&&
    k.to.floor===l.from.floor&&k.eligible&&k.directionKnown)
  if(!rev)return null
  let j=event.sample-1
  while(!truth[j])j--
  const top=j+Math.floor((event.sample-j)/2)
  assert.ok(top>j&&top<event.sample)
  const data=obs.slice(0,top+1)
  const push=(delta,pressure)=>data.push({ms:data.length*500,delta,pressure})
  for(let i=top;i>j;i--)push(obs[i].delta.map(v=>-v),obs[i-1].pressure)
  for(let i=0;i<10;i++)push([0,0],obs[j].pressure)
  return {data,base:truth[j],j}
}

export function returnGrade(c,path){
  const cut=path.slice(c.j+1),b=c.base,last=cut.at(-1)
  const wrong=+cut.some(q=>q.event&&q.event.kind!=='gate')
  const floor=+cut.some(q=>!q.pending&&q.floor!==b.floor)
  const lastHit=+(!last.pending&&last.floor===b.floor&&last.paid===b.paid&&distance(b.point,last.point)<=5)
  return {falseEvent:wrong,wrongFloor:floor,lastHit,unconfirmed:+last.pending}
}

export async function run(log=()=>{}){
  let seed=6101
  const stats={},ref=read('../flat_exit/narrow.json')
  await visitCore(row=>{
    const {map,grid,probe,origin,mode,observations}=row
    const s=seed++
    if(mode!=='stairs')return
    const input={map,grid,probe,origin,prior}
    const turn=returnCase(row)
    const xs=stats[map.key]={reversible:!!turn}
    for(const [cond,obs] of [['clean',observations],['drift',perturb(observations,s)]]){
      for(const [name,make] of Object.entries({flat,pair,projected})){
        const {path,dead}=trace(input,obs,make)
        const g=grade(row,path),v=vertical(row,path)
        const score=xs[cond+'_'+name]={points:path.length,hit5:g.hit5,hit3:g.hit3,missed:g.missed,
          absent:g.noCabinReference,wrongXY:g.wrongXY,wrongFloor:g.wrongFloor,both:g.both,
          gate:g.gate,gateEarly:g.gateEarly,end5:g.end5,dead,...v,...individual(row.events,path),all:+(g.gateEnd&&v.complete)}
        if(name==='flat')assert.equal(g.hit5,ref.stats[map.key+'_stairs'][cond+'_flat'].hit5)
        if(turn){
          const neg=trace(input,cond==='clean'?turn.data:perturb(turn.data,s),make)
          const n=turn.j+1+Math.floor((row.events.find(e=>e.kind==='stairs').sample-turn.j)/2)
          assert.deepEqual(neg.path.slice(0,n),path.slice(0,n))
          score.turn={...returnGrade(turn,neg.path),dead:neg.dead}
        }
        log(map.key,cond,name,g.hit5,v.correct,score.correct5s,score.all,score.turn)
      }
    }
  },{bridgeOptions:{finish}})
  return {synthetic:true,fieldVerified:false,stats}
}
if(process.argv.includes('--pair')){
  const results=await run(console.log)
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(results,null,2)+'\n',{flag:'wx'})
}
