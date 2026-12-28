import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { PhoneTicks } from '../phone_ticks/live.mjs'
import { loadVertical } from './live.mjs'

const root = process.env.JIHAGIL_LIFT_CACHE
const read = type => readFileSync(join(root, 'lift-'+type+'-v1.bin'))
const runtime = await loadVertical(read('causal'), read('pressure'))
const hpa = y => 1000 * Math.exp(-y / 8434.5)
const packet = (k, y) => ({seconds:k/4, pressure:y === null ? [] : [[k/4,hpa(y)]]})

test('unchanged baseline and two recent ticks distinguish both signs', () => {
  for (const d of [1,-1]) {
    const feed = runtime.newSession()
    const out = []
    for (let k=1;k<=40;k++) {
      const u = feed.update(packet(k,d*Math.min(4,Math.max(0,(k/4-3)*1.2))))
      assert.equal(u.updated,k%2===0)
      if (!u.updated) assert.equal(u.direction,0)
      assert.equal(u.liftDirection,0)
      assert.deepEqual(u.liftEvents,[])
      out.push(u)
    }
    assert.equal(out[4].baseSeconds,null)
    assert.equal(out[5].baseSeconds,1.5)
    assert.equal(out[5].heightM,0)
    assert(out.some(u => u.direction===d))
    assert(!out.some(u => u.direction===-d))
    assert(Math.abs(out.at(-1).heightM-4*d)<1e-8)
    assert.equal(out.at(-1).direction,0)
  }
})

test('height reference needs three stable observations and restarts after loss', () => {
  const feed = runtime.newSession()
  let v
  for (let k=1;k<=20;k++) v=feed.update(packet(k,0))
  assert.equal(v.baseSeconds,1.5)
  for (let k=21;k<=26;k++) v=feed.update(packet(k,null))
  assert.equal(v.heightM,null)
  assert.equal(v.baseSeconds,null)
  assert.equal(v.pressureReady,false)
  for (let k=27;k<=32;k++) v=feed.update(packet(k,7))
  assert.equal(v.baseSeconds,8)
  assert.equal(v.heightM,0)
  assert.equal(v.direction,0)
  feed.update(packet(33,-5))
  assert.equal(feed.update(packet(34,-5)).baseSeconds,null)
})

test('height is unavailable until stable, even with pressure direction', () => {
  const feed = runtime.newSession()
  let v
  for (let k=1;k<=28;k++) v=feed.update(packet(k,k/4))
  assert.equal(v.baseSeconds,null)
  assert.equal(v.direction,1)
  assert.equal(v.heightM,null)
})

test('reject clock reuse, future, duplicates, Pa, labels and changed pressure summaries', () => {
  const feed = runtime.newSession()
  const good = packet(1,0)
  for (const bad of [{...good,seconds:.5},{...good,floor:2},{...good,target:'A'},
                     {...good,pressure:[[.25,100000]]},{...good,pressureHpa:900},
                     {...good,accel:[[.251,0,0,9.8]]},{...good,gyro:[[.1,1,1,1],[.1,1,1,1]]}])
    assert.throws(()=>feed.update(bad))
  feed.update(good)
  assert.throws(()=>feed.update(good))
  feed.update(packet(2,0))
  feed.close()
  assert.throws(()=>feed.update(packet(3,0)))
})

test('caller mutation cannot replace the previous half packet', () => {
  const f = runtime.newSession()
  const data = packet(1,0)
  f.update(data)
  data.pressure[0][1]=500
  let v
  for(let k=2;k<=6;k++) v=f.update(packet(k,0))
  assert.equal(v.heightM,0)
  assert.equal(v.baseSeconds,1.5)
})

test('late native observations stay out of the published frame', () => {
  const phone = new PhoneTicks({gravity:'none',delayNs:10_000_000})
  const f = runtime.newSession()
  phone.push({channel:'baro',t_ns:240_000_000,recv_ns:260_000_000,values:[100000]})
  f.update(phone.step(phone.dueNs))
  assert.equal(phone.push({channel:'baro',t_ns:249_000_000,recv_ns:260_000_001,values:[99900]}),false)
  const v = f.update(phone.step(phone.dueNs))
  assert.equal(v.pressureSeconds,.24)
  assert.equal(v.pressureReady,false)
  assert.equal(phone.counts.late,1)
})

test('withdrawn sensor evidence cannot authorize an elevator', () => {
  const f = runtime.newSession()
  for (let k=1;k<=80;k++) {
    const v = f.update({seconds:k/4})
    assert.equal(v.direction,0)
    assert.equal(v.heightM,null)
    assert.equal(v.deltaM,null)
    assert.equal(v.liftDirection,0)
  }
})

test('model files cannot be interchanged', async () => {
  await assert.rejects(loadVertical(read('pressure'), read('causal')))
  const p = read('pressure')
  p[23]^=1
  await assert.rejects(loadVertical(read('causal'),p))
})
