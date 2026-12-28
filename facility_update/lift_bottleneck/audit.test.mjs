import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {classify} from './audit.mjs'
import {review} from './merge.mjs'

test('failures before entry are not charged to an elevator',()=>{
  assert.equal(classify(80,92,10,Infinity,false,false),'lostOver10sBefore')
  assert.equal(classify(80,92,80,1,false,false),'lostWithin10sBefore')
  assert.equal(classify(80,92,81,Infinity,false,false),'wrongFloorOrZone')
  assert.equal(classify(80,92,81,7,false,false),'over5mAtEntry')
  assert.equal(classify(80,92,-1,.2,false,false),'nearWithoutRide')
})
test('cabin loss and receipt after departure have distinct counts',()=>{
  assert.equal(classify(80,92,89,.2,true,false),'lostInCabin')
  assert.equal(classify(80,92,92,.2,true,false),'lostOnExit')
  assert.equal(classify(80,92,93,.2,true,false),'lostAfterExit')
  assert.equal(classify(80,92,-1,.2,true,false),'notConfirmed')
  assert.equal(classify(80,92,-1,.2,true,true),'premature')
})
test('all six groups reproduce the full 18-direction totals',()=>{
  const d=review()
  assert.deepEqual(d,JSON.parse(readFileSync(new URL('summary.json',import.meta.url))))
  for(const q of Object.values(d.devices))for(const arm of Object.values(q))
    assert.equal(arm.attempts,arm.correct+arm.failures)
})
