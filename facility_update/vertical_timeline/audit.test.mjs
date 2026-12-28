import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {observe,score} from './audit.mjs'
import {sum} from '../direction_audit/run.mjs'
const f={direction:'down'}
const ref={paid:true,point:[1,2,3],id:'down'}
const o={paid:true,point:[1,2,3],flight:f}
test('no display does not get internal credit as a visible location',()=>{
  const r=score({pending:true},o,ref)
  assert.equal(r.internalJoint,1)
  assert.equal(r.displayedJoint,0)
  assert.equal(r.missing,1)
})
test('wrong height, direction, horizontal location and fare class all fail',()=>{
  assert.equal(score(o,null,ref).displayedJoint,1)
  for(const diff of [{point:[1,3,3]},{point:[7,2,3]},{flight:{direction:'up'}},{paid:false}]){
    assert.equal(score({...o,...diff},null,ref).displayedJoint,0)
  }
  assert.equal(observe({point:[1,0,3]},2),null)
  assert.equal(score(null,observe({point:[1,0,3],lift:{e:{link:{directionId:'down'}}},paid:true},2),ref).internalJoint,1)
})
test('all missing floor ticks counted and same original 5m totals preserved',()=>{
  const rows=Array.from({length:6},(_,i)=>JSON.parse(readFileSync(new URL('check'+i+'.json',import.meta.url))))
  for(const k of ['centre','side']){
    const total={}
    for(const [i,b] of rows.entries()){
      assert.equal(b.part,i)
      assert.equal(b.fieldVerified,false)
      for(const g of Object.values(b.results)){
        const v=g[k]
        assert.ok(v.displayedJoint<=v.displayed&&v.internalJoint<=v.hiddenDirection)
        assert.equal(v.missing+v.displayed,v.middle)
        sum(total,v)
      }
    }
    assert.equal(total.middle,8353)
    assert.equal(total.absent,total.middle)
    assert.equal(total.points,171076)
    assert.equal(total.hit5,k==='centre'?139590:131426)
  }
})
