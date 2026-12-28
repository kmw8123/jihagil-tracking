import assert from 'node:assert/strict'
import test from 'node:test'
import {merge} from './merge.mjs'
import {load} from '../gate_timing/audit.mjs'

test('every frozen part and paired hit set reproduces the report',()=>{
  const report=merge()
  assert.deepEqual(report,load('../gate_memory/summary.json'))
  const immediate=load('../gate_turn/summary.json')
  for(const [tag,d] of Object.entries(report.results)){
    const z=d.all
    const q=immediate.results[tag].all
    assert.deepEqual(q.before,z.before)
    const vals=[z.before,q.after,z.after].map(x=>x.t.hit5-x.fare.zoneNear)
    assert.deepEqual(vals,tag==='base'?[279282,280114,282400]:[284570,285401,286326])
    assert.deepEqual(z.avoids,q.avoids)
    assert.equal(z.after.t.gateEarly,z.before.t.gateEarly)
    assert.equal(z.before.fare.zoneRestored-z.after.fare.zoneRestored,46)
    assert.ok(z.after.t.jumps>z.before.t.jumps)
    for(const [k,obj] of Object.entries(d.pos)){
      assert.ok(obj.after.t.hit5>obj.before.t.hit5,k)
      assert.ok(obj.after.t.hit3>obj.before.t.hit3,k)
    }
  }
})
