import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {turn} from '../corridor_turn/model.mjs'
import {distance,vector} from '../surface.mjs'
import {read,sum,pins} from '../direction_audit/run.mjs'
import {animation,gap} from '../turn_reference/reference.mjs'
import {root} from '../surface_set/run.mjs'
import {grade} from '../terrain/measure.mjs'

export function score(display,internal,ref){
  const s=display&&!display.pending?display:null
  const match=p=>!!p&&p.paid===ref.paid&&distance(p.point,ref.point)<=5&&
      Math.abs(p.point[1]-ref.point[1])<=.5&&p.flight?.direction===ref.id
  return {middle:1,displayed:+!!s,missing:+!s,issuedDirection:+(!!s&&s.flight?.direction===ref.id),
    hiddenDirection:+(internal?.flight?.direction===ref.id),
    displayedJoint:+match(s),internalJoint:+match(internal)}
}

export function observe(p,h){
  if(!p)return null
  const lift=p.lift?.e
  if(lift&&Number.isFinite(h)){
    return {point:[p.point[0],h,p.point[2]],flight:{direction:lift.link.directionId},paid:p.paid}
  }
  if(p.arc?.kind==='stairs')return {point:p.point,paid:p.paid,flight:{direction:p.arc.link.directionId}}
  return null
}

// Reconstruct only after both model runs have completed. Never use pressure
// or estimated positions to reconstruct the reference.
export function timeline(row,site){
  const {engine,api}=site
  const list=[]
  let frames=0
  for(const e of row.events){
    if(!e.link)continue
    const l=e.link,stairs=l.kind==='stairs'
    let j=e.sample-1
    while(!row.truth[j])--j
    const entry=row.truth[j]
    const delta=vector(l.from.point,l.to.point).map(v=>v/(distance(l.from.point,l.to.point)||1))
    const s=api.nearby(engine,{floor:l.from.floor,paid:entry.paid,p:entry.point,crossings:0},
      stairs?'steps':'lift',undefined,delta)
    assert.ok(s&&s.id===l.id&&s.to.floor===l.to.floor)
    let t=0,part=0
    while(t<1){
      const f=api.rideFrame({s,t,start:entry.point},stairs?1/60:1/30,delta)
      assert.ok(f.t>t&&!f.back&&part<2000)
      t=f.t;part++;frames++
      if(part%15!==0&&!f.done)continue
      j++
      if(f.done){
        assert.equal(j,e.sample)
        assert.ok(gap(f.p,row.truth[j].point)<.001)
      }else{
        assert.equal(row.truth[j],null)
        list.push({point:f.p.slice(),i:j,id:l.directionId,paid:entry.paid})
      }
    }
  }
  assert.equal(frames,row.counts.frames)
  assert.equal(list.length,row.truth.filter(r=>!r).length)
  return {list,frames}
}
export async function collect(i){
  const src=read('batch'+i+'.json')
  assert.deepEqual(src.source,pins())
  const sites=await animation(root)
  const seen={},results={}
  let seqAll=0
  await visitCore(row=>{
    const {origin,mode,observations,map,graph}=row
    const key=map.key+'_'+mode
    const token=JSON.stringify([origin,observations]),lst=seen[key]??=new Set()
    const seq=lst.size
    lst.add(token)
    if(lst.size===seq||seqAll++%6!==i)return
    const d=results[key]??={centre:{},side:{}}
    const seed=193101+seq+(mode==='elevator'?1000:0)+(map.key==='ddp'?2000:0)
    const traces={}
    for(const [k,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const t=turn({origin,graph,prior}),state=[],path=[]
      for(const {ms,pressure,delta} of perturb(r.observations,seed)){
        path.push(t.step({ms,pressure,delta}))
        state.push(observe(t.beam[0],t.h.at(-1)))
      }
      const g=grade(r,path)
      sum(d[k],{runs:1,hit3:g.hit3,hit5:g.hit5,missed:g.missed,absent:g.noCabinReference,points:path.length})
      traces[k]={state,path}
    }
    const {list,frames}=timeline(row,sites[map.key])
    for(const [k,{state,path}] of Object.entries(traces)){
      for(const ref of list)sum(d[k],score(path[ref.i],state[ref.i],ref))
      sum(d[k],{frames})
    }
  },{limit:Infinity,allow:k=>k!=='gangnam',compileStation:fullMap})
  assert.equal(seqAll,281)
  for(const [k,conditions] of Object.entries(results))for(const [kind,count] of Object.entries(conditions)){
    const ref=src.groups[k][kind].after.total
    for(const key of ['runs','hit3','hit5','missed','absent','points'])assert.equal(count[key],ref[key])
    assert.equal(count.middle,count.absent)
  }
  return {results,synthetic:true,fieldVerified:false,part:i}
}
const arg=process.argv.find(v=>v.startsWith('--middle='))
if(arg){
  const n=Number(arg.slice(9))
  assert.ok(Number.isInteger(n)&&n>=0&&n<6)
  const result=await collect(n)
  writeFileSync(new URL('check'+n+'.json',import.meta.url),JSON.stringify(result,null,2)+'\n',{flag:'wx'})
  console.log(n,'matched')
}
