import assert from 'node:assert/strict'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel,safe} from '../approach_graph/offset.mjs'
import {distance,dot,shift,norm} from '../surface.mjs'
import {replay} from '../lift_distance/run.mjs'
import {candidate} from '../lift_distance/model.mjs'
import {restore} from '../lift_history/model.mjs'
const get=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const add=(o,k,n=1)=>o[k]=(o[k]??0)+n
export const open=(graph,n)=>graph.next(n).filter(e=>e.kind==='walk'&&e.len>0&&e.axis&&
  e.b.paid===n.paid&&e.b.floor===n.floor&&Math.abs(e.b.point[1]-n.point[1])<.35)
const compatible=(a,v)=>dot(a,v)>=Math.SQRT1_2*norm(v)
export function flipOffer(graph,x){
  if(!x?.ready||!x.anchor||!x.steps.length||!x.stop)return
  const delta=x.delta.map(v=>-v)
  const alt=candidate(graph,prior,x.anchor,x.steps,x.stop,delta)
  if(!alt)return
  const found=restore(alt,delta,graph)
  const viable=open(graph,found.e.b).filter(e=>compatible(e.axis,delta))
  assert.ok(viable.length)
  return {found,viable}
}

function score(out,x,row,ride,run){
  add(out,'rides')
  const q=flipOffer(row.graph,x)
  if(!q)return
  const {found,viable}=q,idx=ride.sample+1,n=found.e.b
  const trueStep=row.observations[idx].delta
  add(out,'retained')
  add(out,'multipleMatches',+(viable.length>1))
  add(out,'up',+(found.e.b.point[1]>found.e.a.point[1]))
  const same=found.e.link.directionId===ride.link.directionId
  add(out,'matchingLift',+same)
  add(out,'twoDistinctArcs',+open(row.graph,n).some(e=>compatible(e.axis,trueStep)&&!viable.includes(e)))
  add(out,'opposesActual',+viable.some(e=>dot(e.axis,trueStep)<=-Math.SQRT1_2*norm(trueStep)))
  add(out,'allowsActual',+viable.some(e=>compatible(e.axis,trueStep)))
  add(out,'oppositeEdgeSupported',+viable.some(e=>safe(n,[shift(n.point,e.axis,Math.min(e.len,2))],row.probe)))
  add(out,'literalFlipSupported',+safe(n,[shift(n.point,trueStep,-1)],row.probe))
  const actual=run.trial.path
  add(out,'active',+run.extra.has(500*idx))
  add(out,'emitted',+actual.slice(idx-1,idx+10).some(p=>p.event?.directionId===ride.link.directionId))
  add(out,'unmodifiedWouldPass',+!!candidate(row.graph,prior,x.anchor,x.steps,x.stop,x.delta))
  for(const delay of [1,5]){
    const j=ride.sample+2*delay,t=row.truth[j],pred=actual[j]
    const res=out['at'+delay]??={}
    if(!t){add(res,'unscored');continue}
    if(!pred||pred.pending){add(res,'pending');continue}
    const d=distance(t.point,pred.point)
    add(res,t.floor!==pred.floor?'wrongFloor':d>5?'over5':d>3?'over3':'within3')
  }
}
export async function replayPrevious(prefix){
  const registry=get('../lift_distance/'+prefix+'.json')
  const seen={},bySite={},totals={}
  let routes=0
  await visitCore(row=>{
    const {map,origin,graph,observations}=row
    const set=seen[map.key]??=new Set(),token=JSON.stringify([origin,observations])
    if(set.has(token))return
    const seq=set.size
    set.add(token)
    const seed=(prefix==='base'?193101:813711)+1000+seq+(map.key==='ddp'?2000:0)
    const input={graph,prior,origin}
    for(const [kind,r] of Object.entries({centre:row,side:parallel(row,seq%2?-1:1)})){
      const samples=perturb(r.observations,seed),run=replay(input,samples)
      const site=(bySite[map.key]??={})[kind]??={}
      const out=totals[kind]??={}
      add(out,'extra',run.extra.size)
      for(const ride of r.events.filter(e=>e.kind==='elevator')){
        const x=run.checks.get(ride.sample+1)
        for(const target of [site,out])score(target,x,r,ride,run)
      }
    }
    if(++routes%30===0)console.log(prefix,routes)
  },{limit:Infinity,allow:(k,m)=>k!=='gangnam'&&m==='elevator',compileStation:fullMap})
  assert.equal(routes,188)
  for(const [kind,t] of Object.entries(totals)){
    const r=registry.totals[kind].changes
    assert.equal(t.retained,r.controls.reverseExit)
    assert.equal(t.rides,r.controls.attempts)
    assert.equal(t.extra,r.synthetic.extra)
  }
  return {synthetic:true,fieldVerified:false,prefix,routes,totals,bySite}
}

export function write(name,data){
  const url=new URL(name,import.meta.url)
  if(existsSync(url))assert.deepEqual(get(name),data)
  else writeFileSync(url,JSON.stringify(data,null,2)+'\n',{flag:'wx'})
}
if(process.argv.includes('--exit-history')){
  const name=process.argv.includes('--fresh')?'fresh':'base'
  const data=await replayPrevious(name)
  write(name+'.json',data)
  console.log(name,data.totals)
}
