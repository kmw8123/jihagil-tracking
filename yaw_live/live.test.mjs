import test from 'node:test'
import assert from 'node:assert/strict'
import {YawLive, Display, missing} from './live.mjs'

const step = (tick, extra = {}) => ({
  tick, base:[1,2], target:[4,6], floor:-2, heading:false, magnetic:false, ...extra
})
const near = (v, w) => assert.ok(Math.abs(v-w) <= 1e-12)
const warm = screen => {
  for (let n=1; n<=11; n++) {
    assert.deepEqual(screen.step(step(n, {target:null})),
      {position:[1,2], held:false, active:false, floor:-2})
  }
}

test('first 11 ticks use the incumbent, 12th is six seconds', () => {
  assert.equal(missing(11,false,false),false)
  assert.equal(missing(12,false,false),true)
  const screen = new YawLive('replace')
  warm(screen)
  const a = screen.step(step(12, {floor:-3}))
  assert.equal(a.active,true)
  near(a.position[0],1.9)
  near(a.position[1],3.2)
  assert.equal(a.floor,-3)
  const b = screen.step(step(13))
  near(b.position[0],2.8)
  near(b.position[1],4.4)
})

test('a heading or magnetic callback on the boundary cancels permanently', () => {
  for (const kind of ['heading','magnetic']) {
    for (const when of [1,11,12]) {
      const screen = new YawLive('brake')
      for (let n=1; n<=32; n++) {
        const a = screen.step(step(n,{[kind]:n===when}))
        assert.equal(a.active,false)
        assert.deepEqual(a.position,[1,2])
      }
    }
  }
})

test('recovery keeps the speed cap until caught up, no brake on base', () => {
  const screen = new YawLive('brake')
  warm(screen)
  for (let tick=12; tick<=14; tick++) screen.step(step(tick,{target:[9,2]}))
  for (const [tick,x] of [[15,4],[16,2.5],[17,1],[18,1]]) {
    const a=screen.step(step(tick,{heading:tick===15,target:null}))
    assert.deepEqual(a,{position:[x,2],active:false,held:false,floor:-2})
  }
})

test('lowpass uses 55 percent of remaining distance, then caps', () => {
  const d = new Display([0,0],'lowpass')
  assert.deepEqual(d.step([4,4],[10,0],true).position,[1.5,0])
  near(d.step([4,4],[2.5,0],true).position[0],2.05)
  near(d.step([4,4],[2.5,0],true).position[0],2.2975)
  assert.equal(d.step([2,0],null,false).position[0],2)
})

test('a sharp reversal is held exactly once if the opposite target persists', () => {
  const d = new Display([0,0],'brake')
  assert.deepEqual(d.step([1,0],null,false),{position:[1,0],held:false})
  assert.deepEqual(d.step([0,0],[-7,0],true),{position:[1,0],held:true})
  assert.deepEqual(d.step([0,0],[-7,0],true),{position:[-.5,0],held:false})
})

test('strictly over ten centimetres and strictly over 120 degrees', () => {
  for (const [len,angle,want] of [[.1,180,false],[.10001,180,true],
                                   [1,119.999,false],[1,120.001,true],[1,90,false]]) {
    const d = new Display([-len,0],'brake')
    d.step([0,0],null,false)
    const a = angle*Math.PI/180
    assert.equal(d.step([0,0],[Math.cos(a),Math.sin(a)],true).held,want)
  }
  const d=new Display([-1,0],'brake')
  d.step([0,0],null,false)
  assert.equal(d.step([0,0],[-.1,0],true).held,false)
})

test('bad input, duplicate ticks and gaps leave state untouched', () => {
  assert.throws(()=>new YawLive('other'),RangeError)
  const d=new YawLive('brake')
  warm(d)
  for (const f of [step(11),step(13),step(12,{heading:1}),step(12,{target:[NaN,1]}),
                    step(12,{floor:NaN}),step(12,{heading:true,base:[1,Infinity]})]) {
    assert.throws(()=>d.step(f),RangeError)
  }
  assert.equal(d.step(step(12)).active,true)
})

test('walk instances do not share state or retain a mutable coordinate pair', () => {
  const a=new YawLive('replace'), b=new YawLive('replace')
  const p=[1,2]
  const out=a.step(step(1,{base:p,heading:true}))
  p[0]=20
  out.position[1]=-30
  for (let n=2; n<=12; n++) {
    assert.deepEqual(a.step(step(n)).position,[1,2])
  }
  warm(b)
  assert.equal(b.step(step(12)).active,true)
})
