// Synthetic inputs only. Run with node --test survey_mix/stream.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import {Tracker} from './stream.mjs'

const origin = [0,0,1]
const still = [0,0]
const raw = [4,0,1]
const bank = (bias=0, ...trees) => ({
  format:1, variant:'route', width:64, bias,
  trees:[...trees,...Array.from({length:140-trees.length}, () => [0])]
})
const split = (index,threshold,left,right) => [[index,threshold,1,2],left,right]
const close = (a,b) => assert.ok(Math.abs(a-b) < 1e-10)

test('every float32 column matches a synthetic Python estimator.evidence row', () => {
  // 30 half-second ticks below, raw hypothesis at tick 29. Paired trees test
  // both sides of each feature to better than one float32 ULP.
  const expected = [
    3.605551242828369,-3.130495071411133,1.7888543605804443,0,0,0,
    2.965784788131714,-2.496101140975952,1.6016738414764404,
    1.9002923965454102,-1.7143187522888184,.8198915719985962,
    5.666666507720947,-4.621207237243652,3.2795662879943848,2.2360680103302,
    1,2.108185052871704,1.4907119274139404,4,
    9.062284469604492,-7.043613910675049,5.7019734382629395,6.174544334411621,
    .9204467535018921,5.5339860916137695,3.913119077682495,12,
    5.926634788513184,-4.807546138763428,3.4659054279327393,9.519716262817383,
    .7095577716827393,2.3717081546783447,1.6770509481430054,24,
    .5412316918373108,.7907755374908447,-.04703522473573685,-.010614277794957161,
    .6000000238418579,.8500000238418579,.15000000596046448,
    .3185829818248749,.7099788784980774,-.41733723878860474,-.11942879110574722,
    .6666666865348816,.8500000238418579,.15000000596046448,
    .012162922881543636,.4010447859764099,-.35250574350357056,-.33190080523490906,
    .8199999928474426,.8500000238418579,.15000000596046448,
    .5412316918373108,.7907755374908447,1,7,1.9477696418762207,1,1
  ]
  assert.equal(expected.length,64)
  const trees = expected.flatMap((x,k) => [
    split(k,x,0,-1), split(k,x-(Math.abs(x)||1)*1e-9,-1,0)
  ])
  const t = new Tracker(bank(.5,...trees),'research')
  for (let i=0; i<30; i++) {
    const a=i/3, b=i/4
    const grid = i%2 ? null : [[a+1.5,b+.5,.7],[a-1,b+2,.85],[a+6,b-1,.6]]
    t.update([a-2,b+3,0],[a,b,0],i<19 ? [.25,.5] : [.5,-.25],grid)
  }
  assert.equal(t.gain,.5)
  assert.deepEqual(t.target,[29/3-2,29/4+3])
})

test('mode sets the radio bit and the confirmation threshold separately', () => {
  for (const [mode,value,count] of [['phone',.12,1],['external',.17,1],['research',.17,0]]) {
    const t = new Tracker(bank(0,split(63,.5,.12,.17)),mode)
    for (let i=0; i<3; i++) {
      const p = t.update(raw,origin,still)
      assert.deepEqual(p,[i===2 && count ? .85 : 0,0,1])
      assert.equal(t.gain,i ? value : 0)
    }
    assert.equal(t.active,count)
  }
})

test('a correction requires two consistent targets, then decays after a miss', () => {
  const t = new Tracker(bank(.22),'research')
  t.update(raw,origin,still)
  t.update(raw,origin,still)
  assert.deepEqual(t.update([8,0,1],origin,still),origin)
  assert.deepEqual(t.update([11,0,1],origin,still),[.85,0,1])
  close(t.update(origin,origin,still)[0],.85**2)
  assert.equal(t.active,1)
  t.reset()
  assert.deepEqual(t.target,still)
  assert.equal(t.active,0)
  assert.equal(t.gain,0)
  assert.deepEqual(t.update(raw,raw,still,[]),raw)
})

test('gap and changed floors clear evidence but not display speed limits', () => {
  const t = new Tracker(bank(.9),'phone')
  t.update(raw,origin,still,[[10,0,1]])
  t.update(raw,origin,still)
  assert.equal(t.update(null,[null,null,null],still),null)
  assert.deepEqual(t.target,still)
  const p=[10,0,2]
  assert.deepEqual(t.update(p,p,still),[3,0,2])
  assert.equal(t.gain,0)
  assert.deepEqual(t.update(p,p,still,[[20,0,1]]),[4.5,0,2])
  assert.equal(t.gain,.9)
  t.update(origin,origin,still)
  assert.equal(t.gain,0)
  t.update(origin,origin,still)
  assert.equal(t.gain,0)
  t.update(raw,origin,still)
  assert.equal(t.gain,.9)
  for (const args of [[p,origin,still],[null,origin,still],[raw,origin,[NaN,0]]]) {
    assert.ok(t.update(...args))
    assert.equal(t.gain,0)
    t.update(raw,origin,still)
    assert.equal(t.gain,0)
  }
  assert.equal(t.active,0)
})

test('odd tick advances the last grid with inertial motion and never reuses an expired cell', () => {
  const t = new Tracker(bank(0,split(6,0,.5,0)),'external')
  const grid=[[2,0,.8],[4,0,2],[null,null,.9],[6,5,0]]
  t.update(origin,origin,still,grid)
  grid[1][0]=100
  t.update(origin,origin,[1,0])
  // The second-ranked cell at this same tick must not cast a second vote.
  close(t.target[0],5)
  assert.equal(t.gain,.5)
  for (let i=2;i<=16;i++) {
    t.update(origin,origin,still)
    assert.equal(t.gain,i<16 ? .5 : 0)
  }
})

test('zero and negative scores keep the view, valid distances use strict bounds', () => {
  for (const [x,g] of [[.25,0],[.251,.2],[99,.2],[100,0]]) {
    const t = new Tracker(bank(.2),'external')
    t.update(origin,origin,still)
    t.update([x,0,1],origin,still)
    assert.equal(t.gain,g)
  }
  for (const bias of [0,-.2]) {
    const t = new Tracker(bank(bias),'external')
    t.update(origin,origin,still)
    t.update(raw,origin,still)
    assert.deepEqual(t.target,still)
    assert.equal(t.gain,0)
  }
})

test('input and returned arrays are isolated, errors do not advance the clock', () => {
  const doc=bank(.25,split(62,.5,.1,0))
  const t=new Tracker(doc,'phone')
  doc.trees[0][0][2]=0
  assert.throws(() => t.update(raw,origin,still,Array(9).fill(raw)))
  assert.throws(() => t.update(raw,origin,[0]))
  const p=[0,0,1]
  const out=t.update(raw,p,still,[])
  p[0]=50
  out[0]=50
  assert.throws(() => t.update(raw,origin,still,[]))
  assert.deepEqual(t.update(raw,origin,still),origin)
  t.target[0]=100
  assert.deepEqual(t.update(raw,origin,still,[]),[.85,0,1])
  assert.equal(t.gain,.35)
})

test('bad banks, disconnected trees, shared children and invalid splits are refused', () => {
  assert.throws(() => new Tracker(bank(),'unknown'))
  for (const patch of [{trees:[]},{bias:NaN},{width:63},{format:2},{variant:'other'}])
    assert.throws(() => new Tracker({...bank(),...patch},'phone'))
  for (const tree of [[0,0],[],[Infinity],[[1,0,0,1],0],[[1,0,1,1],0],
    [[1,0,1,3],0,0],split(-1,1,0,0),split(64,1,0,0),split(1,NaN,0,0)])
    assert.throws(() => new Tracker(bank(0,tree),'phone'))
})
