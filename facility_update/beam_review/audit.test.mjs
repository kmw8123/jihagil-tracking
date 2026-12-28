import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {measure,review,gap} from './audit.mjs'

test('A point above or outside the fare boundary is not on the right surface',()=>{
  const ref={point:[0,0,0],paid:-1}
  assert.equal(gap({w:{point:[3,.1,4],paid:-1}},ref),5)
  assert.equal(gap({w:{point:[0,0,0],paid:0}},ref),Infinity)
  assert.equal(gap({w:{point:[0,.31,0],paid:-1}},ref),Infinity)
})
test('Loss at proposal and after pruning are separate',()=>{
  const start={alive:true,kept:0,created:0,pending:false,pass:true}
  const trial=(created,alive)=>review([start,{...start,created,kept:7,alive},start],5,1)
  assert.equal(trial(6,false).empty,1)
  assert.equal(trial(6,true).outside,1)
  assert.equal(trial(0,true).removed,1)
  assert.equal(trial(0,true).back,1)
})
test('Recording rejection reasons preserves the original model and controls',async()=>{
  const load=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
  const {causes,...d}=await measure()
  assert.deepEqual(d,load('./summary.json'))
  assert.deepEqual(causes,load('./causes.json'))
  for(const row of Object.values(d.details)){
    assert.equal(row.retained+row.empty+row.outside+row.removed,row.cases)
    assert.ok(row.nearby>=row.pendingNearby+row.wrongNearby)
  }
})
