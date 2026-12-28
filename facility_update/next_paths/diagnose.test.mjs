import test from 'node:test'
import assert from 'node:assert/strict'
import {explain} from './diagnose.mjs'
import {read} from '../terrain/measure.mjs'

test('Distinguish an empty beam from a withheld announcement',()=>{
  const t={t:{beam:[]},v:{wait:[{link:{kind:'gate'}}]}}
  assert.equal(explain(t,{pending:true}),'empty')
  t.t.beam.push({})
  assert.equal(explain(t,{pending:true}),'queued_gate')
  t.t.beam[0].ride={}
  assert.equal(explain(t,{pending:true}),'inLift')
  assert.equal(explain(t,{pending:false}),'visible')
})

test('Loss of the last candidate is counted once, pending time on every known tick',()=>{
  const r=read('../next_paths/diagnosis.json')
  const ref=read('../next_paths/summary.json')
  const count=x=>Object.values(x).reduce((a,b)=>a+b,0)
  assert.equal(count(r.end),ref.n)
  assert.equal(count(r.empty),count(r.context))
  assert.equal(count(r.empty),r.end.empty)
  let missed=0,early=0
  for(const [name,x] of Object.entries(r.causes)){
    const q=ref.totals['joint_'+name]
    assert.equal(count(x),q.points)
    assert.equal(count(x)-x.visible,q.missed)
    missed+=q.missed
    early+=q.gateEarly
  }
  assert.equal(count(r.distress),missed)
  assert.equal(r.early.length,early)
  for(const q of r.early)assert.ok(q.seconds>0)
})
