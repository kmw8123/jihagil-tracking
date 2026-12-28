import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {pair} from '../lift_distance/model.mjs'
import {distance} from '../surface.mjs'
import {write} from './history.mjs'
import {compile,scenes} from './scenes.mjs'
import {watchExit} from './model.mjs'
const add=(o,k,n=1)=>o[k]=(o[k]??0)+n
const at=(o,k)=>o[k]??={}

// No labels, known landing times, cabin state, post-ride position or
// destination in this API. Exit checks begin only after model output.
export function observe({graph,origin,prior,probe},samples){
  const f=pair({graph,origin,prior})
  let watch=null,last=null
  return samples.map(({ms,pressure,delta})=>{
    const x={ms,pressure,delta}
    const path=f.step(x)[1]
    if(path.event){
      watch=watchExit({graph,prior,probe},path.event)
      last=path.event
    }
    return {path,last,q:watch?.(x)}
  })
}
const by=(o,tag,key)=>add(at(o,tag),key)
function score(s,d,track){
  const {ride,kind,at:start,edge,path,level,link}=d
  add(s,'runs')
  const calls=track.flatMap(({path:p},i)=>p.event?.kind==='elevator'?[{i,l:p.event}]:[])
  const seen=calls.length>0
  const onTime=calls.length===1&&calls[0].l.directionId===link.directionId&&
    calls[0].i>=start&&calls[0].i<=start+10
  add(s,'called',+seen)
  add(s,'onTime',+(ride&&onTime))
  add(s,'wrongDirection',+(ride&&calls.some(c=>c.l.directionId!==link.directionId)))
  add(s,'falseRide',+(!ride&&seen))
  add(s,'premature',+(ride&&calls.some(c=>c.i<start)))
  add(s,'beforeWalk',+calls.some(c=>c.i<=start))
  const view=track.slice(start+1)
  assert.equal(view.length,10)
  const time=i=>i<0?'held':String(i+1)
  const correct=i=>ride&&view[i].last?.directionId===link.directionId
  const match=i=>correct(i)&&view[i].q?.best?.e===edge
  const finalReturn=kind==='back'||kind==='quick'
  const returned=view.findIndex(t=>t.q?.best?.returned)
  by(s,'returnTick',time(returned))
  if(returned>=0){
    const valid=finalReturn&&match(returned)&&Math.abs(returned-(kind==='quick'?1:7))<=2
    add(s,valid?'rightReturn':'wrongReturn')
  }
  by(s,'firstUniqueTick',time(view.findIndex(t=>t.q?.landings===1)))
  add(s,'uniqueWrongAtFirst',+(ride&&view[0].q?.landings===1&&!match(0)))
  add(s,'firstErrorFixed',+(ride&&view[0].q?.landings===1&&!match(0)&&match(9)))
  add(s,'initialMulti',+(view[0].q?.landings>1))
  add(s,'multiToCorrect',+(ride&&view[0].q?.landings>1&&match(9)))
  for(const i of [0,1,3,9]){
    const {q,path:old}=view[i],b=at(s,'tick'+(i+1))
    add(b,'observed',+!!q)
    add(b,'unique',+(q?.landings===1))
    add(b,'multiple',+(q?.landings>1))
    add(b,'right',+!!match(i))
    add(b,'wrongOutlet',+(ride&&q?.landings===1&&!match(i)))
    add(b,'sourcePossible',+(q?.sources>0))
    const loc=(name,p,f)=>by(b,name,!p?'held':f!==level?'floor':distance(p,path[i])<=3?'hit3':
      distance(p,path[i])<=5?'within5':'over5')
    loc('original',old.pending?null:old.point,old.floor)
    loc('projected',q?.best?.point,q?.best?.e.a.floor)
  }
  // A provisional display can change. Also count the first irreversible
  // acceptance to capture errors hidden by a good final estimate.
  for(const key of ['distinct','decisive']){
    const b=at(s,key),j=view.findIndex(t=>t.q?.[key])
    add(b,'claimed',+(j>=0))
    add(b,'correct',+(j>=0&&!!match(j)))
    add(b,'false',+(j>=0&&!match(j)))
    add(b,'held',+(j<0))
    by(b,'tick',time(j))
  }
}
function summary(out){
  for(const s of Object.values(out)){
    for(const k of ['distinct','decisive']){
      const x=s[k]
      assert.equal(x.correct+x.false+x.held,s.runs)
    }
    for(const i of [1,2,4,10])for(const tag of ['original','projected'])
      assert.equal(Object.values(s['tick'+i][tag]).reduce((n,v)=>n+v,0),s.runs)
  }
}
export async function audit(){
  const inventory={},totals={},parts={}
  await visitCore(({graph,map,probe})=>{
    const site=inventory[map.key]={}
    let index=0,sameData,unchanged={}
    for(const d of scenes({graph,probe},site)){
      const {origin,data,kind}=d
      if(kind==='exit'||kind==='pressureOnly')index++
      const seed=172011+(map.key==='ddp'?0:500)+index
      for(const noise of ['exact','drift']){
        const samples=noise==='exact'?data.slice():perturb(data,seed)
        if(kind==='firstFlipped'){
          const j=d.at+1
          samples[j]={...samples[j],delta:samples[j].delta.map(x=>-x)}
        }
        let track
        if(kind==='identical'){
          assert.equal(sameData,data)
          // Both physical labels have precisely the same input.
          track=unchanged[noise]
        }else track=observe({origin,graph,probe,prior},samples)
        if(kind==='exit'){
          sameData=data
          unchanged[noise]=track
        }
        const group=at(totals,noise)
        score(at(group,kind),d,track)
        for(const k of [d.up?'up':'down',d.many?'branching':'single',map.key,...(d.opposite?['opposite']:[])]){
          const b=at(at(parts,noise),k)
          score(at(b,kind),d,track)
        }
      }
    }
    console.log(map.key,site)
  },{limit:1,allow:(k,m)=>k!=='gangnam'&&m==='elevator',compileStation:compile})
  assert.equal(inventory.ddp.directions+inventory.wangsimni.directions,36)
  for(const n of Object.keys(totals)){
    summary(totals[n])
    for(const groups of Object.values(parts[n]))summary(groups)
    assert.equal(totals[n].exit.runs,totals[n].firstFlipped.runs)
  }
  // Keep the full timing and position tables only at the experiment level.
  for(const subsets of Object.values(parts))for(const group of Object.values(subsets)){
    for(const s of Object.values(group)){
      delete s.firstUniqueTick
      delete s.returnTick
      for(const k of ['distinct','decisive'])delete s[k].tick
      for(const tick of [1,2,4])delete s['tick'+tick]
    }
  }
  const report={synthetic:true,fieldVerified:false,inventory,totals,parts}
  assert.ok(JSON.stringify(report,null,2).length<500000)
  return report
}
if(process.argv.includes('--exit-scenes')){
  const data=await audit()
  write('scenes.json',data)
  console.log('completed',Object.fromEntries(Object.entries(data.totals.drift).map(([k,r])=>[k,r.runs])))
}
