import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Coupled,quiet,traversable} from './model.mjs'
const start={point:[0,0,0],floor:'B1',paid:false}
const entry={kind:'gate',directionId:'gate_1',from:{...start,axis:[1,0]},to:{...start,paid:true}}
const step=(ms,x,extra={})=>({...start,ms,pending:false,point:[x,0,0],event:null,...extra})
const graph={at:()=>[]}
const probe=(p,target)=>({...p,point:target[0],crossings:0})
const make=guard=>new Coupled({origin:start,graph,probe,prior:{}},guard)
const r=(m,t,a,b,d=.5,live=true)=>m.choose({ms:t,delta:[d,0]},[a,b],[live,true])

test('transition requires the same fare zone, verified surface or same directed stair',()=>{
  const f=step(0,0),g=step(500,1)
  assert.ok(traversable(f,g,probe))
  assert.equal(traversable(f,g,()=>null),false)
  assert.equal(traversable(f,{...g,paid:true},probe),false)
  assert.equal(traversable(f,{...g,floor:'B2'},probe),false)
  assert.equal(traversable(f,g,()=>({...g,crossings:1})),false)
  const stairs=(id,progress)=>({...f,flight:{direction:id,progress}})
  assert.ok(traversable(stairs('a',.2),stairs('a',.4)))
  assert.ok(!traversable(stairs('a',.2),stairs('b',.4)))
  assert.ok(!traversable(stairs('a',.4),stairs('a',.2)))
})

test('a valid survivor can resume but a jump and an old agreement cannot',()=>{
  for(const [t,d,accept] of [[500,1,true],[500,2,false],[8500,1,false]]){
    const m=make(false)
    r(m,0,step(0,0),step(0,0))
    const q=r(m,t,quiet(t),step(t,d),0,false)
    assert.equal(!q.pending,accept)
    assert.equal(m.switched,accept)
  }
})
test('never silently transfer across a different previously announced gate',()=>{
  const m=make(false),a=step(0,1,{paid:true,event:entry})
  r(m,0,a,{...a,event:{...entry,directionId:'b'}})
  assert.ok(r(m,500,quiet(500),step(500,1,{paid:true}),0,false).pending)
})

test('an unresolved entry may not be announced when waiting or going back',()=>{
  const m=make(true),a=step(0,1,{paid:true,event:entry})
  assert.ok(r(m,0,a,step(0,.4)).pending)
  assert.ok(r(m,500,step(500,1,{paid:true}),step(500,.4),0).pending)
  assert.ok(r(m,1000,step(1000,1,{paid:true}),step(1000,.4),-.25).pending)
  assert.equal(m.published.length,0)
  assert.equal(r(m,1500,step(1500,1,{paid:true}),{...a,ms:1500}).event,entry)
  assert.equal(m.published.length,1)
})

test('all time samples accounted for in both scenario groups',()=>{
  for(const name of ['paired','additional']){
    const d=JSON.parse(readFileSync(new URL(name+'.json',import.meta.url)))
    for(const r of Object.values(d.summary))for(const k of ['original','capped','relay','guarded']){
      const q=r[k]
      assert.equal(q.points,q.hit5+q.missed+q.absent+q.wrongXY+q.wrongFloor+q.both)
      assert.equal(q.hit5,r.original.hit5+q.gained-q.lost)
      assert.ok(q.hit3<=q.hit5&&q.all<=q.end5&&q.gateOnTime<=q.gate)
    }
  }
})
