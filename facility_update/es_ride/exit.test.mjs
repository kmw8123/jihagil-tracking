import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {walk} from './exit.mjs'

const hit={ms:0,point:[0,0,0],a:1,b:0,paid:false,floor:'low',lane:{to:{point:[0,0,0],axis:[1,0]}}}
const open=(a,steps)=>({point:steps.at(-1),paid:a.paid,crossings:0})
const rows=Array.from({length:6},(_,i)=>({ms:500*(i+1),pressure:1000,delta:[.6,0]}))

test('holds the first step and cannot cross obstacles or paid boundaries',()=>{
  assert.equal(walk(hit,rows.slice(0,1),open).length,0)
  assert.equal(walk(hit,rows,open).length,5)
  for(const deny of [()=>null,(a,p)=>({...open(a,p),paid:true}),(a,p)=>({...open(a,p),crossings:1})])
    assert.equal(walk(hit,rows,deny).length,0)
  const shifted=walk(hit,rows,(a,steps)=>steps.at(-1)[0]>3?null:open(a,steps))
  assert.equal(shifted.length,5)
  assert.equal(shifted.at(-1).f,-1)
  assert.deepEqual(shifted.slice(0,-1),walk(hit,rows.slice(0,-1),open))
})
test('no advancement on missing pressure or implausible displacement',()=>{
  for(const patch of [{pressure:NaN},{delta:[0,0]},{delta:[0,-2]}])
    assert.equal(walk(hit,rows.map(q=>({...q,...patch})),open).length,0)
})
test('the fixed comparison includes delayed exits and preserves its incomplete results',()=>{
  const r=JSON.parse(readFileSync(new URL('./exits.json',import.meta.url)))
  assert.equal(r.uniquePrefixes,3)
  for(const data of Object.values(r.profiles)){
    for(const arm of Object.values(data)){
      assert.equal(arm.pool.others,36)
      assert.equal(arm.pool.falseOther,0)
      assert.equal(arm.pool.early,0)
      assert.equal(arm.pool.targets,12)
      assert.ok(arm.pool.retained<=arm.pool.hit5)
    }
    assert.equal(data.moving.before.early,4)
    assert.equal(data.shifted.before.hit5,4)
    assert.equal(data.shifted.pool.hit5,8)
    assert.equal(data.longer.pool.hit5,4)
  }
})
