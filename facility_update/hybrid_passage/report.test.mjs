import test from 'node:test'
import assert from 'node:assert/strict'
import {load} from '../gate_timing/audit.mjs'
import {merge} from './merge.mjs'
test('mixed-signal profiles cover only the reported records and retain all failures',()=>{
  const q=merge(),a=q.all
  assert.deepEqual(q,load('../hybrid_passage/summary.json'))
  assert.ok(q.synthetic&&!q.fieldVerified)
  assert.equal(Object.values(q.meta.development).reduce((s,g)=>s+g.usable,0),5)
  assert.equal(Object.values(q.meta.development).reduce((s,g)=>s+g.segments,0),199)
  assert.equal(a.joint.t.points,171076)
  assert.equal(a.joint.t.hit5,33285)
  assert.equal(a.corrected.t.hit5,44547)
  assert.ok(a.corrected.t.gateWrong>a.joint.t.gateWrong)
  assert.ok(a.corrected.t.jumps>a.joint.t.jumps)
  assert.equal(a.perturbed.clipped,10)
  assert.equal(a.perturbed.above135cm,79318)
})
