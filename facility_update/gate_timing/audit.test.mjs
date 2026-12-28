import test from 'node:test'
import assert from 'node:assert/strict'
import {gateCase,classify,load} from './audit.mjs'

const ref=paid=>({floor:'B1',paid,point:[0,0,0]})
const r={events:[{kind:'gate',sample:2,bankIndex:0}],truth:[false,false,true,true,true,true,true].map(ref)}
const pass=(bankIndex=0)=>({kind:'gate',bankIndex,to:{paid:true}})
const pos=(paid,d=6,event=null)=>({floor:'B1',point:[d,0,0],pending:false,paid,event})
test('entry event timing and bank are independent of final coordinates',()=>{
  for(const [path,label] of [[[pos(true,0,pass())],'early'],[[{},{},pos(true,0,pass())],'correct'],
    [[{},{},pos(true,0,pass(1))],'wrongBank'],[[{},{},{}],'missed'],[[{event:pass()},{event:pass()}],'multiple']])
    assert.equal(gateCase(r,path).label,label)
})
test('a missing frame splits visible runs, near or wrong-floor positions are excluded',()=>{
  const path=[pos(true,4),pos(true),pos(false),{pending:true},pos(false),{...pos(false),floor:'B2'},pos(true)]
  const data={},flags=path.map(()=>({free:true,paid:false,near:false,legal:false}))
  classify(r,path,flags,2,data)
  assert.deepEqual(data.total,data.missed)
  const c=data.total
  assert.equal(c.ticks,3)
  assert.equal(c.paidNear,1)
  assert.equal(c.lags,2)
  assert.equal(c.leads,1)
  assert.equal(c.streaks,2)
  assert.equal(c.restoredStreaks,2)
  assert.equal(c.affectedRestored,1)
})
test('a delayed but correct notification can coexist with earlier unpaid errors',()=>{
  const path=r.truth.map((p,i)=>pos(i>=6,9,i===6?pass():null))
  const data={}
  classify(r,path,path.map(()=>({free:true,paid:true,near:true,legal:true})),Infinity,data)
  assert.equal(data.correct.walks,1)
  assert.equal(data.correct.lags,4)
  assert.equal(data.correct.near5Paid,4)
  assert.equal(data.correct.restoredTicks,0)
})
test('counts from the prior display analysis are preserved for both disturbances',()=>{
  const data=load('summary.json')
  assert.ok(data.synthetic&&!data.fieldVerified)
  for(const [k,v] of Object.entries(data.results)){
    const {total,...groups}=v.all
    assert.equal(total.restoredTicks,k==='base'?238:138)
    assert.equal(total.walks,562)
    assert.equal(total.lags+total.leads,total.ticks)
    for(const [key,value] of Object.entries(total))
      assert.equal(Object.values(groups).reduce((s,g)=>s+(g[key]??0),0),value)
  }
})
