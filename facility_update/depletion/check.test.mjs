import test from 'node:test'
import assert from 'node:assert/strict'
import {Watch,recovery,terminal,rejected} from './inspect.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {contact,project} from '../contact/model.mjs'
import {Retrace} from '../retrace/model.mjs'
import {read} from '../terrain/measure.mjs'

const origin={floor:'1F',point:[0,0,0],paid:false}
const grid={level:()=> '1F',nearest:()=>0,xyz:()=>[0,0,0],walk:p=>p,pitch:.15}
const input={map:{pinned:true,scene:true,links:[]},origin,grid,probe:()=>null,prior}
const w={point:[0,0,0],paid:-1,i:0}
const v={dx:.15,dz:0,d:.15}
test('distinguish partial contact, fare, vertical gap and blocked substep',()=>{
  const mock=(d,y=0,paid=-1)=>({...grid,walk:()=>({...w,point:[d,y,0],paid})})
  for(const [example,label] of [[mock(0),'grid.stopped'],[mock(.02),'grid.short'],
    [mock(.08,0,0),'fare.contact'],[mock(.15,.35),'grid.verticalGap']]){
    assert.equal(project(example,w,v),null)
    assert.equal(rejected(example,w,v),label)
  }
  assert.ok(project(mock(.08),w,v).loss>0)
})

test('no measurable displacement triggers no-motion gate in recovery',()=>{
  const copy=new Watch(input),original=new Retrace(input,contact)
  for(const s of [{ms:0,delta:[0,0],pressure:1000},{ms:500,delta:[0,0],pressure:999.9}]){
    assert.deepEqual(copy.step(s),original.step(s))
  }
  assert.deepEqual(copy.stats,original.stats)
  assert.equal(terminal(grid,copy.failed.at(-1),{},'flat'),'height')
  assert.equal(recovery(copy.failed,prior,{},false),'noMotion')
})

test('eight failed retries leave original state and timing intact',()=>{
  const copy=new Watch(input),original=new Retrace(input,contact)
  for(let i=0;i<10;i++){
    const s={ms:i*500,delta:[i===9?.60:0,0],pressure:1000}
    assert.deepEqual(copy.step(s),original.step(s))
  }
  assert.deepEqual(copy.stats,original.stats)
  assert.equal(copy.failed.length,8)
  const retry={}
  assert.equal(terminal(grid,copy.failed.at(-1),{},'flat'),'grid')
  assert.equal(recovery(copy.failed,prior,retry,false),'allRejected')
  assert.deepEqual(retry.attempts,{emptyNow:8})
  assert.deepEqual(copy.stats,original.stats)
})

test('an accepted partial projection can fail only after contact memory is applied',()=>{
  const surface={...grid,walk:(p,x,z)=>({...p,point:[p.point[0]+x*.5,0,p.point[2]+z*.5]})}
  const T=contact(surface)
  const make=()=>new T(input.map,origin,prior,input.probe)
  const before=make(),actual=make()
  before.beam[0].drag=actual.beam[0].drag=.59
  const s={ms:0,delta:[.6,0],pressure:1000}
  const control=make()
  control.step(s)
  assert.ok(control.beam.length)
  const raw=actual.step(s)
  assert.equal(actual.beam.length,0)
  assert.equal(terminal(surface,{before,s,raw},{},'flat'),'drag')
})

test('competing winding histories cannot be accepted based only on end coordinates',()=>{
  const before={h:[],beam:[],step(s){
    this.beam=[{w,key:s.delta[1]<0?'forward':'alternate',level:'1F'}]
    return {}
  }}
  const trace=[{before,s:{ms:0,delta:[.6,0],pressure:1000},raw:{pending:true}}]
  const stats={}
  assert.equal(recovery(trace,prior,stats,true),'disagree')
  assert.deepEqual(stats.disagreement,{history:1})
  assert.equal(stats.attempts.candidate,8)
})

test('all active candidates are accounted for, including rejected restoration trials',()=>{
  const d=read('../depletion/result.json')
  const total=t=>Object.values(t).reduce((a,b)=>a+b,0)
  assert.equal(d.walks,193)
  assert.equal(d.deaths,163)
  assert.deepEqual(d.seed,[4001,4193])
  assert.equal(d.matched,true)
  const {active,retrace,control}=d
  for(const t of [d.empty,d.context,active.family,active.contextFamily,active.best,active.width,
    retrace.window,retrace.outcome,d.pair.joint,d.pair.mode,d.pair.previousSuccesses]){
    assert.equal(total(t),163)
  }
  assert.equal(total(active.parents),Object.entries(active.width).reduce((a,[k,b])=>a+k*b,0))
  assert.ok(total(active.proposals)>=total(active.parents))
  const attempts=163-(retrace.outcome.noMotion??0)
  assert.equal(total(retrace.valid),attempts)
  assert.equal(total(retrace.attempts),attempts*8)
  assert.equal(total(retrace.bias),attempts*8)
  assert.equal(control.multi,retrace.outcome.disagree??0)
  assert.equal(control.attempts,control.restarts+attempts)
  assert.equal(d.direct.metrics.bestM.n,total(d.direct.priorMatches))
  assert.equal(d.direct.metrics.bestM.n,total(d.direct.lastOutput))
})
