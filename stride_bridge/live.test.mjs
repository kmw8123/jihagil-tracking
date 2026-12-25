import test from 'node:test'
import assert from 'node:assert/strict'
import {crc32} from 'node:zlib'
import {decode, Pace, INTERVAL_MS} from './live.mjs'

// Artificial one-split trees. No measured samples or exported weights.
function seal(b) {
  b.writeUInt32LE(crc32(b.subarray(0, -4)), b.length - 4)
  return b
}
function fixture() {
  const b = Buffer.alloc(16 + 96 * 38 + 4)
  b.write('JHPACE01')
  b.writeUInt16LE(24, 8)
  b.writeUInt16LE(96, 10)
  b.writeUInt16LE(9, 12)
  for (let k = 0; k < 96; k++) {
    const i = 16 + 38 * k
    b.writeUInt16LE(3, i)
    b.writeInt16LE(23, i + 2)
    b.writeUInt16LE(2, i + 4)
    b.writeDoubleLE(.25, i + 6)
    b.writeInt16LE(-1, i + 14)
    b.writeDoubleLE(.125, i + 18)
    b.writeInt16LE(-1, i + 26)
    b.writeDoubleLE(2, i + 30)
  }
  return seal(b)
}
function row(activity, last = 0) {
  const x = new Float64Array(24)
  x[0] = activity
  x[23] = last
  return x
}
test('tree inputs use float32 while decisions and leaf values use doubles', () => {
  const bytes = fixture()
  const model = decode(bytes.buffer)
  assert.equal(model.features, 24)
  assert.equal(model.nodes, 288)
  assert.equal(model.trees, 96)
  assert.equal(model.predict(row(1, .25)), .125)
  assert.equal(model.predict(row(1, .25 + 1e-10)), .125)
  assert.equal(model.predict(row(1, .25 + 1e-7)), 2)
  const packed = Buffer.concat([Buffer.alloc(13), bytes, Buffer.alloc(20)])
  const slice = packed.subarray(13, 13 + bytes.length)
  const other = decode(slice)
  slice.fill(0)
  assert.equal(other.predict([...row(.14, .1)]), .125)
})
test('stops and omissions preserve momentum, measured and virtual zero differ', () => {
  assert.equal(INTERVAL_MS, 250)
  const instance = new Pace(decode(fixture()))
  const first = instance.step(row(.14, 1), true)
  assert.equal(first.status, 'moving')
  assert.equal(first.speed, .8 * 1.1 + .2 * 1.85)
  assert.deepEqual(instance.step(row(.14 - 1e-11), true), {raw:.125,speed:0,status:'stopped'})
  assert.deepEqual(instance.step(row(1), false), {raw:.125,speed:0,status:'missing'})
  assert.deepEqual(instance.step(null, false), {raw:null,speed:0,status:'missing'})
  assert.equal(instance.step(row(.14), true).speed, .8 * first.speed + .2 * .45)
  instance.reset()
  assert.deepEqual(instance.step(row(.14, 1), true), first)
})
test('malformed input and nonfinite features cannot change the next prediction', () => {
  const tracker = new Pace(decode(fixture()))
  for (const x of [null, [], row(NaN), row(1,Infinity), row(1,1e100), new Float32Array(25)]) {
    assert.throws(() => tracker.step(x, true))
  }
  assert.throws(() => tracker.step(row(1), 0))
  assert.equal(tracker.step(row(.5), true).speed, .8 * 1.1 + .2 * .45)
})
test('reject changed layout, truncation, corrupt checksum, invalid branches and leaves', () => {
  assert.throws(() => decode(fixture().subarray(0, 10)))
  const bad = fixture()
  bad[30] ^= 1
  assert.throws(() => decode(bad))
  for (const edit of [
    b => b.writeUInt16LE(25, 8),
    b => b.writeUInt16LE(2, 16),
    b => b.writeInt16LE(24, 18),
    b => b.writeUInt16LE(1, 20),
    b => b.writeDoubleLE(Infinity, 22),
    b => b.writeUInt16LE(1, 32)
  ]) {
    const b = fixture()
    edit(b)
    assert.throws(() => decode(seal(b)))
  }
  assert.throws(() => decode(seal(Buffer.concat([fixture(), Buffer.alloc(1)]))))
})
