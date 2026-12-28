import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {Filter} from '../corridor_graph/model.mjs'
import {Gap,horizon} from './model.mjs'
import {Exit} from './exit.mjs'
import {score,events,window} from './score.mjs'

const pressure=y=>1000*Math.exp(-y/8434.5)
const step=(m,x=0,p=1000)=>m.step({ms:m.clock+500,pressure:p,delta:[x,0]})
function route(kind='walk'){
  const a={point:[0,0,0],floor:0,paid:false,id:0,axis:[1,0]}
  const vertical=['stairs','elevator'].includes(kind)
  const len=kind==='elevator'?0:2
  const b={point:[len,vertical?2:0,0],floor:+vertical,paid:kind==='gate',id:1}
  const link={eligible:true,directionKnown:true,kind,from:a,to:b,directionId:'forward',bankIndex:1,center:[1,0,0]}
  const edge={a,b,id:0,len,axis:len?[1,0]:null,link,kind}
  return {origin:a,prior:{speed_log:.04,angle_rad:.20},graph:{at:()=>[a],next:n=>n===a?[edge]:[]}}
}
function withheld(q){
  assert.ok(q.pending)
  assert.equal(q.event,null)
  assert.equal(q.point,undefined)
}
test('valid readings match mode 2 exactly; first null does not damage origin at rest',()=>{
  const r=route(),a=new Filter(r,40,2),b=new Gap(r),c=new Gap(r)
  for(const x of [0,0,1,1,0])assert.deepEqual(step(a,x),step(b,x))
  for(let i=0;i<horizon;i++)withheld(step(c,0,null))
  assert.equal(c.ref,undefined)
  assert.equal(step(c,0,987).pending,false)
  assert.equal(c.ref,987)
})
test('no height anchor and first displacement cannot manufacture a starting pressure',()=>{
  const m=new Gap(route())
  withheld(step(m,1,null))
  withheld(step(m,0,999))
  assert.equal(m.beam.length,0)
})
test('mild missing pressure retains displacement, no replay of a past output',()=>{
  const m=new Gap(route())
  step(m)
  const past=step(m,1,null)
  const out=step(m,1)
  assert.equal(out.pending,false)
  assert.equal(out.point[0],2)
  withheld(past)
})
test('no output for a permanent outage or timed-out reappearance',()=>{
  const m=new Gap(route())
  step(m)
  for(let j=0;j<60;j++)withheld(step(m,0,null))
  withheld(step(m))
  assert.equal(m.beam.length,0)
})
test('no approval during gate crossing even if projected motion suffices',()=>{
  const m=new Gap(route('gate'))
  step(m)
  withheld(step(m,1,null))
  withheld(step(m,1.14,null))
  for(const q of m.beam)assert.equal(q.queue.length,0)
  const live=step(m)
  assert.equal(live.event.kind,'gate')
  assert.equal(step(m).event,null)
})
test('stairs need three new pressures after the outage and cannot use the earlier stable history',()=>{
  const m=new Gap(route('stairs'))
  for(let j=0;j<5;j++)step(m)
  withheld(step(m,1,null))
  withheld(step(m,1.14,null))
  assert.equal(m.h.length,0)
  for(let i=0;i<2;i++)withheld(step(m,0,pressure(2)))
  assert.equal(step(m,0,pressure(2)).event.kind,'stairs')
})
test('a lift cannot be confirmed during missing pressure nor after only three new ticks',()=>{
  const m=new Gap(route('elevator'))
  step(m)
  for(let i=0;i<4;i++)withheld(step(m,0,null))
  for(let i=0;i<3;i++)withheld(step(m,0,pressure(2)))
})
test('bad deltas are never treated as a stop; clocks stay strict',()=>{
  const m=new Gap(route())
  assert.throws(()=>m.step({ms:5,pressure:null,delta:[0,0]}),/Nonconsecutive/)
  step(m)
  withheld(step(m,NaN,null))
  assert.equal(m.beam.length,0)
})
test('a position that is ambiguous at the exact end stays unconfirmed',()=>{
  for(const kind of ['gate','stairs']){
    const m=new Gap(route(kind))
    step(m)
    withheld(step(m,1,null))
    withheld(step(m,1,null))
    for(let i=0;i<3;i++)withheld(step(m,0,pressure(kind==='gate'?0:2)))
  }
})
test('a tentative exit must be supported by three fresh destination pressures',()=>{
  const r=route('elevator'),a=r.graph.next(r.origin)[0].b
  const b={...a,id:2,point:[2,2,0]}
  const next=r.graph.next
  r.graph.next=n=>n===a?[{a,b,len:2,axis:[1,0],id:2,kind:'walk'}]:next(n)
  for(const target of [0,2]){
    const m=new Exit(r)
    step(m)
    for(const y of [.5,.8,1.1,1.5])withheld(step(m,0,pressure(y)))
    withheld(step(m,0,null))
    withheld(step(m,1,null))
    for(let j=0;j<2;j++)withheld(step(m,0,pressure(target)))
    const q=step(m,0,pressure(target))
    if(target===0)withheld(q)
    else assert.equal(q.event.kind,'elevator')
  }
})
test('stale, duplicate, wrong direction and early events stay distinct from misses',()=>{
  const r=route('gate'),edge=r.graph.next(r.origin)[0]
  const evt={event:edge.link}
  const g={kind:'gate',sample:1,bankIndex:1}
  const q=events([evt,evt,evt,{event:{...edge.link,from:edge.b,to:edge.a}}],[g],g)
  assert.equal(q.matched,1)
  assert.equal(q.falseGate,3)
  assert.equal(q.early,1)
  const late=events([...Array(12).fill({}),evt],[g],g)
  assert.equal(late.matched,1)
  assert.equal(late.matched5,0)
})
test('missing, cabin and unknown ticks cannot be successes',()=>{
  const p=route().origin
  const truth=[p,null,p,p,p]
  const path=[{pending:true},p,p,p,p]
  const r=score({truth,events:[]},path,{j:0,n:1})
  assert.equal(r.hit5,3)
  assert.equal(r.ticks,5)
  assert.equal(r.unlabeled,1)
  assert.equal(r.resume_two,1)
  assert.equal(window(path,truth,1,3).two,0)
})
test('aggregate fingerprints and stuck controls',()=>{
  const data=JSON.parse(readFileSync(new URL('summary.json',import.meta.url)))
  assert.equal(data.synthetic,true)
  assert.equal(data.fieldVerified,false)
  assert.equal(data.prefixChecks,32)
  for(const [k,pin] of Object.entries(data.source)){
    assert.equal(createHash('sha256').update(readFileSync(new URL(k,import.meta.url))).digest('hex'),pin)
  }
  function inspect(x){
    if(Array.isArray(x))assert.ok(x.length<=100)
    if(x&&typeof x==='object')Object.values(x).forEach(inspect)
  }
  inspect(data)
  const follow=JSON.parse(readFileSync(new URL('followup.json',import.meta.url)))
  inspect(follow)
  for(const [k,pin] of Object.entries(follow.source)){
    assert.equal(createHash('sha256').update(readFileSync(new URL(k,import.meta.url))).digest('hex'),pin)
  }
  assert.equal(follow.prefixes,32)
  for(const [name,arms] of Object.entries(follow.arms)){
    for(const [n,{gap,exit}] of Object.entries(arms)){
      assert.deepEqual(gap,data.totals[name]['elevator_arrival_'+n].candidate)
      assert.equal(exit.gapHit+exit.gapClaim+exit.falseRide+exit.falseGate,0)
      assert.equal(exit.target5,8)
      assert.equal(exit.landing_two,8)
    }
  }
  for(const group of Object.values(data.totals)){
    for(const [key,{base,candidate}] of Object.entries(group)){
      assert.equal(base.ticks,candidate.ticks)
      assert.equal(base.afterHit,0)
      assert.equal(base.dead,base.runs)
      assert.equal(candidate.gapHit+candidate.gapClaim,0)
      if(key==='never')assert.deepEqual(candidate,base)
    }
    assert.equal(group.initial_1.candidate.resume_two,16)
    assert.equal(group.initial_4.candidate.resume_two,16)
  }
})
