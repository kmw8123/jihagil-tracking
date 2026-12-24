import test from 'node:test'
import assert from 'node:assert/strict'
import {CorridorLive, Follow, Damp} from './live.mjs'

const high = [.7,.1,.2,.50,1,6]
const low = [.3,.1,.2,.50,1,6]
const frame = (tick, fields={}) => ({
  tick, base:[0,0,-1], previous:[-20,0,-1], candidate:[15,0,-1],
  delta:[0,0], quality:high, ...fields,
})
const near = (x,y) => assert.ok(Math.abs(x-y)<1e-10)

test('four of six including weak frames, four metre boundary, weighted anchor', () => {
  const f = new Follow()
  let r
  for (const [i,x] of [0,null,0,0,null,4].entries()) {
    r=f.step(frame(i+1,{base:[.5,0,-1], quality:x===null ? low : high, candidate:[x??0,0,-1]}))
    assert.equal(r.accepted,i===5)
  }
  near(r.position[0],.5+.42*.81*(.5*4+.5*1-.5))
  const g=new Follow()
  for (const [j,x] of [0,0,0,4.001].entries())
    assert.equal(g.step(frame(j+1,{candidate:[x,0,-1]})).accepted,false)
  const h=new Follow()
  for (const [i,q] of [high,high,low,high,low,low,high].entries())
    assert.equal(h.step(frame(i+1,{quality:q})).accepted,false)
})

test('movement compensation acts before the four metre distance test', () => {
  const moving = new Follow(), fixed = new Follow()
  for (let t=1;t<=4;t++) {
    const candidate=[4*t,0,-1]
    assert.equal(moving.step(frame(t,{candidate,delta:[4,0]})).accepted,t===4)
    assert.equal(fixed.step(frame(t,{candidate})).accepted,false)
  }
})

test('strict probability thresholds and unused entries', () => {
  for (const quality of [[.4,.1,1,.5,1,6],[.7,.46,0,.5,1,6],[.7,.1,0,.024,.05,6],
                          [.7,.1,0,.22,1,6],[.7,null,0,.5,1,6],null]) {
    const f = new Follow()
    for (let t=1;t<=6;t++) assert.equal(f.step(frame(t,{quality})).active,false)
  }
  const g=new Follow()
  for (let t=1;t<=4;t++)
    assert.equal(g.step(frame(t,{quality:[.7,.1,null,.5,1,NaN]})).active,t===4)
})

test('six extra ticks of confirmation, then bounded decay and zero snap', () => {
  const f = new Follow()
  for (let t=1;t<=3;t++) assert.equal(f.step(frame(t)).active,false)
  const confirmed=f.step(frame(4))
  assert.ok(confirmed.accepted)
  near(confirmed.position[0],.85)
  for (let t=5;t<=10;t++) {
    const r=f.step(frame(t,{quality:low}))
    assert.equal(r.active,true)
    assert.equal(r.accepted,false)
    near(r.position[0],.85*(t-3))
  }
  const first=f.step(frame(11,{quality:low}))
  assert.equal(first.active,false)
  near(first.position[0],.85*6)
  let last
  for (let t=12;t<=50;t++) last=f.step(frame(t,{quality:low}))
  assert.deepEqual(last.position,[0,0,-1])
})

test('large disagreement saturates before display speed limiting', () => {
  const f=new Follow()
  let last
  for (let t=1;t<=125;t++) last=f.step(frame(t,{candidate:[900,0,-1]}))
  near(last.position[0],38*.81)
})

test('missing inputs and inconsistent floors erase the reference immediately', () => {
  for (const fields of [{delta:null},{previous:null},{candidate:null},
                        {previous:[1,1,0]},{candidate:[1,1,2]}]) {
    const f=new Follow()
    for (let t=1;t<=4;t++) f.step(frame(t))
    const off=f.step(frame(5,fields))
    assert.deepEqual(off,{position:[0,0,-1],accepted:false,active:false})
    for (let t=6;t<=9;t++) assert.equal(f.step(frame(t)).accepted,t===9)
  }
  const d=new Follow()
  for (let t=1;t<=4;t++) d.step(frame(t))
  for (let t=5;t<=8;t++) {
    const r=d.step(frame(t,{base:[0,0,0],previous:[0,0,0],candidate:[15,0,0]}))
    assert.equal(r.position[2],0)
    assert.equal(r.active,t===8)
  }
})

test('gaps stay missing and the elapsed speed budget accumulates', () => {
  const c=new CorridorLive()
  c.step(frame(1))
  for (const [tick,base] of [[2,null],[3,[null,NaN,-1]]]) {
    const r=c.step(frame(tick,{base}))
    assert.deepEqual(r.follow,tick===2?[null,null,null]:[null,null,-1])
    assert.deepEqual(r.follow,r.damped)
    assert.equal(r.held,false)
  }
  const r=c.step(frame(4,{base:[40,0,-1]}))
  assert.deepEqual(r.follow,[4.5,0,-1])
  assert.deepEqual(r.follow,r.damped)
})

test('a true reversal pauses for one contiguous same-floor tick', () => {
  const d=new Damp()
  d.step(1,[0,0,-1])
  d.step(2,[1,0,-1])
  assert.deepEqual(d.step(3,[-8,0,-1]),{position:[1,0,-1],held:true})
  assert.deepEqual(d.step(4,[-8,0,-1]),{position:[-.5,0,-1],held:false})
  assert.equal(d.step(5,[1,0,-2]).held,false)
  d.step(6,null)
  assert.equal(d.step(7,[0,0,-2]).held,false)
})

test('both lengths must exceed 10 cm and angle must exceed 120 degrees', () => {
  for (const [l,theta,expect] of [[.1,180,false],[.101,180,true],[1,119.9,false],[1,120.1,true]]) {
    const d=new Damp()
    d.step(1,[-l,0,0])
    d.step(2,[0,0,0])
    const a=theta*Math.PI/180
    assert.equal(d.step(3,[Math.cos(a),Math.sin(a),0]).held,expect)
  }
  const d=new Damp()
  d.step(1,[-1,0,0])
  d.step(2,[0,0,0])
  assert.equal(d.step(3,[-.1,0,0]).held,false)
})

test('ordered ticks, no mutation on malformed input and separate walks', () => {
  const a=new CorridorLive(), b=new CorridorLive()
  const input=frame(1)
  const first=a.step(input)
  first.follow[0]=9
  first.damped[1]=10
  input.base[0]=20
  for (const bad of [frame(1),frame(3),frame(2,{quality:[.8]}),frame(2,{base:[0,0,'-1']})])
    assert.throws(()=>a.step(bad),RangeError)
  for (let t=2;t<=4;t++) assert.equal(a.step(frame(t)).active,t===4)
  assert.deepEqual(b.step(frame(1)).follow,[0,0,-1])
})
