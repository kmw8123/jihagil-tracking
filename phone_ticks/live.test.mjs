import assert from 'node:assert/strict'
import test from 'node:test'
import {PhoneTicks, TICK_NS, gravityFromRotation} from './live.mjs'
import {InputStream} from '../imu_bridge/input.mjs'
import {Displacement} from '../imu_bridge/live.mjs'
import {Pace} from '../stride_bridge/live.mjs'

const MS = 1_000_000
const event = (channel, t, values, recv = t) => ({channel, t_ns:t*MS, recv_ns:recv*MS, values})
const close = (x,y,eps = 1e-10) => assert(Math.abs(x-y) < eps)
const xyz = (a,b) => { for (let i=0;i<3;i++) close(a[i], b[i]) }

test('Android quaternion projects world up into the device, independent of yaw', () => {
  const r = Math.SQRT1_2
  xyz(gravityFromRotation([0,0,0]), [0,0,9.81])
  xyz(gravityFromRotation([r,0,0,r]), [0,9.81,0])
  xyz(gravityFromRotation([0,r,0,r]), [-9.81,0,0])
  xyz(gravityFromRotation([0,0,r,r,-1]), [0,0,9.81])
  xyz(gravityFromRotation([0,1,0,0]), [0,0,-9.81])
  xyz(gravityFromRotation([1.000001,0,0]), [0,0,-9.81])
  for (let i=0; i<720; i++) {
    const a = i*.03, b = Math.sin(i*.02), c = Math.cos(i*.07)
    const [s,t,u] = [a,b,c].map(v=>Math.sin(v/2))
    const [p,q,r] = [a,b,c].map(v=>Math.cos(v/2))
    // Compose yaw(a), pitch(b), roll(c). The transformed up axis uses only b,c.
    const v = [u*q*p-r*t*s, r*t*p+u*q*s, r*q*s-u*t*p, r*q*p+u*t*s]
    const up = [-9.81*Math.sin(b), 9.81*Math.cos(b)*Math.sin(c), 9.81*Math.cos(b)*Math.cos(c)]
    xyz(gravityFromRotation(v), up)
    xyz(gravityFromRotation(v.map(x=>-x)), up)
    xyz(gravityFromRotation(v.slice(0,3).map(x=>v[3]<0?-x:x)), up)
  }
  for (const v of [[], [2,0,0], [0,0,0,0], [0,0,NaN], [0,0,0,Infinity]])
    assert.throws(()=>gravityFromRotation(v))
})

test('elapsed clock, mutable callbacks, pressure conversion and missing pressure', () => {
  const s = new PhoneTicks()
  const values = new Float32Array([1,2,3])
  s.push(event('acc', 0, values, 4))
  values.fill(9)
  s.push(event('baro', 1, [101325], 25))
  s.push(event('baro', 250, [101320]))
  s.push(event('gyro', 240, [0,0,1]))
  s.push(event('rotation', 200, [0,0,0]))
  assert.throws(()=>s.step(TICK_NS+1))
  const batch = s.step(TICK_NS)
  assert.deepEqual(batch.accel, [[0,1,2,3]])
  assert.deepEqual(batch.pressure, [[.001,1013.25],[.25,1013.2]])
  assert.equal(batch.pressureHpa, 1013.2)
  assert.equal(batch.seconds,.25)
  assert.equal(s.push(event('gyro', 250, [0,0,1], 251)),false)
  assert.equal(s.counts.late,1)
  const next = s.step(s.dueNs)
  assert.deepEqual(next.pressure,[])
  assert.deepEqual(next.gyro,[])
  assert.equal(next.pressureHpa,null)
})

test('bounded publication latency retains late callbacks without future measurements', () => {
  const s = new PhoneTicks({delayNs:10*MS})
  s.push(event('acc', 250, [1,2,3], 260))
  s.push(event('acc', 252, [4,5,6], 260))
  s.push(event('baro', 259, [100100], 260))
  assert.throws(()=>s.push(event('gyro', 250, [0,0,1], 261)))
  assert.throws(()=>s.step(TICK_NS))
  const t1 = s.step(260*MS)
  assert.equal(t1.seconds,.25)
  assert.deepEqual(t1.accel,[[.25,1,2,3]])
  assert.equal(t1.pressureHpa,null)
  assert.equal(s.push(event('gyro', 250, [0,0,1], 261)),false)
  const t2 = s.step(510*MS)
  assert.deepEqual(t2.accel,[[.252,4,5,6]])
  assert.equal(t2.pressureHpa,1001)
  assert.deepEqual(t2.gyro,[])
})

test('linear acceleration requires current or past gravity less than 200 ms old', () => {
  const s = new PhoneTicks({acceleration:'linear', gravity:'gravity'})
  s.push(event('linear', 10, [0,1,0]))
  s.push(event('linear', 11, [0,2,0]))
  s.push(event('gravity', 11, [0,0,9.8]))
  s.push(event('gravity', 200, [0,9.8,0]))
  const batch = s.step(s.dueNs)
  assert.deepEqual(batch.accel, [[.011,0,2,9.8]])
  batch.gravity[1][2] = 0
  s.push(event('linear', 399, [0,0,1]))
  s.push(event('linear', 400, [0,0,2]))
  assert.deepEqual(s.step(s.dueNs).accel, [[.399,0,9.8,1]])
  assert.equal(s.counts.unpaired,2)
})

test('empty and missing frames do not drift, valid measurements resume', () => {
  const s = new PhoneTicks()
  const stream = new InputStream(.25)
  const pace = new Pace({predict:()=>1.2})
  function tick() {
    const {ok,x,heading} = stream.step(s.step(s.dueNs))
    return {...pace.step(x,ok), heading}
  }
  for (let i=0; i<200; i++) {
    const x = i*20
    if (x>s.nextNs/MS) {
      const prev = tick()
      assert.equal(prev.status,'moving')
      close(prev.heading,.25-.5*(x-20)/1000)
    }
    s.push(event('rotation',x,[Math.SQRT1_2,0,0]))
    s.push(event('acc',x,[0,9.81+Math.sin(x/50),0]))
    s.push(event('gyro',x,[0,.5,0]))
  }
  close(tick().heading,.25-.5*3.98)
  assert.deepEqual(tick(),{status:'missing',speed:0,raw:1.2,heading:null})
  s.push(event('rotation',4490,[0,0,0]))
  s.push(event('acc',4490,[0,0,9.81]))
  s.push(event('gyro',4490,[0,0,5]))
  close(tick().heading,.25-.5*3.98)
  s.close()
  assert.throws(()=>s.push(event('acc',0,[0,0,9.81])))
  assert.throws(()=>s.step(TICK_NS))
  const restarted = new InputStream(0).step(new PhoneTicks().step(TICK_NS))
  assert.equal(restarted.ok,false)
  assert.equal(restarted.heading,null)
})

test('two ticks feed displacement and keep physical pressure time across a delayed receipt', () => {
  const phone = new PhoneTicks({delayNs:10*MS})
  const d = new Displacement({predict:()=>1.2},0)
  for (let t=0;t<=500;t+=10) {
    phone.push(event('acc',t,[0,0,9.81+Math.sin(t/50)],t+5))
    phone.push(event('gyro',t,[0,0,0],t+5))
    phone.push(event('rotation',t,[0,0,0],t+5))
    if (t===250) {
      phone.push(event('baro',t,[101325],t+10))
      assert.equal(d.step(phone.step(phone.dueNs)), null)
    }
  }
  const out = d.step(phone.step(phone.dueNs))
  assert.equal(out.ms,500)
  assert.equal(out.motion,'moving')
  assert.equal(out.pressureMs,250)
  assert.equal(out.pressure,1013.25)
  close(out.delta[0],(.8*1.1+.2*1.2)*.25+(.8*(.8*1.1+.2*1.2)+.2*1.2)*.25)
  close(out.delta[1],0)
  d.step(phone.step(phone.dueNs))
  const gap = d.step(phone.step(phone.dueNs))
  assert.equal(gap.motion,'missing')
  assert.equal(gap.pressure,null)
  assert.deepEqual(gap.delta,[0,0])
})

test('unknown channels, non-finite values, duplicates and reversed clocks fail closed', () => {
  const s = new PhoneTicks()
  assert.throws(()=>new PhoneTicks({delayNs:TICK_NS}))
  assert.throws(()=>new PhoneTicks({gravity:'magnetic'}))
  for (const key of ['labels','modes','gps','magnetic','wifi','linear','gravity','constructor'])
    assert.throws(()=>s.push(event(key,1,[1,2,3])))
  for (const bad of [event('baro',5,[0]),event('baro',5,[1013.25]),event('gyro',10,[0,0,0],9),
    event('acc', -1,[0,0,9]), event('acc',1,[0,'0',1]),event('gyro', 10,[0,0,NaN]),
    event('gyro', 10,[0,0,Infinity]),event('gyro',0.0000001,[0,0,0]),
    event('rotation',1,[0,2,0]),event('acc', 1e10,[0,0,9])])
    assert.throws(()=>s.push(bad))
  s.push(event('acc', 10, [1,2,3],20))
  assert.throws(()=>s.push(event('acc', 10, [0,0,0],20)))
  assert.throws(()=>s.push(event('acc', 11, [0,0,0],15)))
  assert.deepEqual(s.step(s.dueNs).accel,[[.01,1,2,3]])
})
