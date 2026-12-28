// Only relative receipt ms, Android channel and three sensor values cross this pipe.
// No file writes, control labels, checkpoints, position, pressure or participant IDs.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {decode} from '../../stride_bridge/live.mjs'
import {Displacement} from '../../imu_bridge/live.mjs'

export function replay(bytes, model) {
  const fields = new Map([[1,'accel'], [4,'gyro'], [9,'gravity']])
  assert(bytes.length > 0 && bytes.length % 40 === 0)
  const walk = new Displacement(model, 0)
  const reports = []
  let previous = -1
  const batch = ms => ({seconds: ms / 1000, accel: [], gyro: [], gravity: []})
  let until = 250, b = batch(until)
  function flush() {
    const out = walk.step(b)
    if (out) {
      assert.equal(out.ms, (reports.length+1)*500)
      assert(out.delta.every(Number.isFinite))
      reports.push([...out.delta, out.motion])
    }
    until += 250
    b = batch(until)
  }
  for (let offset=0; offset<bytes.length; offset+=40) {
    const ms = bytes.readDoubleLE(offset)
    const channel = fields.get(bytes.readDoubleLE(offset+8))
    assert(channel && Number.isSafeInteger(ms) && ms >= 0 && ms >= previous)
    const xyz = [16,24,32].map(k => bytes.readDoubleLE(offset+k))
    assert(xyz.every(Number.isFinite))
    while(ms > until) flush()
    b[channel].push([ms / 1000,...xyz])
    previous = ms
  }
  // Do not synthesize additional ticks beyond the last sensor receipt.
  if(previous === until) flush()
  return reports
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const weights = readFileSync(process.argv[2])
  const expected = JSON.parse(readFileSync(new URL('../../pace_transfer/portable.json',import.meta.url),'utf8'))
  assert.equal(createHash('sha256').update(weights).digest('hex'), expected.digest)
  const packets = replay(readFileSync(0),decode(weights))
  process.stdout.write(JSON.stringify(packets))
}
