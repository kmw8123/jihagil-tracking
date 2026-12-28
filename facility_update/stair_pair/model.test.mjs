import test from 'node:test'
import assert from 'node:assert/strict'
import {aligned} from './model.mjs'
import {individual,returnGrade,returnCase} from './measure.mjs'

const prior={angle_rad:.25,speed_log:.1},ride={a:[0,0,0],b:[10,5,0],t:.5}
const v={dx:.4,dz:.1,d:Math.hypot(.4,.1),cost:0}
test('A registered moving hypothesis can align to the same flight in either direction',()=>{
  for(const sign of [1,-1]){
    const q=aligned({...v,dx:v.dx*sign},ride,prior,.15)
    assert.equal(Math.sign(q.dx),sign)
    assert.equal(q.d,v.d)
    assert.equal(Math.abs(q.dz),0)
    assert.ok(q.cost>0)
  }
})
test('A perpendicular motion, a missing flight and a large overshoot cannot align',()=>{
  assert.equal(aligned({...v,dx:0},ride,prior,.15),undefined)
  for(const r of [null,{...ride,t:0},{...ride,t:1},{...ride,t:.99},{...ride,b:[0,2,0]}])
    assert.equal(aligned(v,r,prior,.15),undefined)
  assert.ok(aligned(v,{...ride,t:.965},prior,.15).d<v.d)
})
test('An individual later event can match even when the first was missed',()=>{
  const event={kind:'stairs',directionId:'down'}
  const events=[{kind:'stairs',link:{...event,directionId:'other'},sample:0},{kind:'stairs',link:event,sample:1}]
  assert.deepEqual(individual(events,[{event},{event},{event}]),{correct5s:1,unmatched:2})
  assert.equal(individual(events,[...Array(12).fill({}),{event}]).correct5s,0)
})
test('A reversal requires the registered opposite direction and pays for missing results',()=>{
  const b={paid:false,floor:'hi',point:[0,3,0]}
  const link={kind:'stairs',id:'a',from:b,to:{floor:'lo'}}
  const row={truth:[b,null,{floor:'lo'}],events:[{kind:'stairs',link,sample:2}],
    observations:[{pressure:999},{delta:[.5,.2],pressure:1000},{}],map:{links:[]}}
  assert.equal(returnCase(row),null)
  row.map.links.push({...link,from:link.to,to:b,directionKnown:true,eligible:true})
  const t=returnCase(row)
  assert.deepEqual(t.data[2].delta,[-.5,-.2])
  assert.equal(t.data.at(-1).pressure,999)
  assert.equal(returnGrade(t,[b,{pending:true}]).lastHit,0)
  assert.equal(returnGrade(t,[b,b]).lastHit,1)
  assert.equal(returnGrade(t,[b,{...b,event:link}]).falseEvent,1)
  assert.equal(returnGrade(t,[b,{...b,floor:'lo'}]).wrongFloor,1)
})
