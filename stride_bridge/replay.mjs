// Binary pipe for parity checks. The process receives no reference labels or predictions.
// Input doubles: 24 features, validity bit, new-walk bit. Output: raw, speed, status code.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {decode, Pace} from './live.mjs'

const model = decode(readFileSync(process.argv[2]))
const player = new Pace(model)
const input = readFileSync(0)
const width = 26 * 8
assert(input.length > 0 && input.length % width === 0)
const results = Buffer.alloc(input.length / width * 24)
const x = new Float64Array(24)
const codes = {missing: 0, stopped: 1, moving: 2}
for (let at = 0, dst = 0; at < input.length; at += width, dst += 24) {
  const valid = input.readDoubleLE(at + 24 * 8)
  const begin = input.readDoubleLE(at + 25 * 8)
  assert(valid === 0 || valid === 1)
  assert(begin === 1 || (at && begin === 0))
  if (begin) player.reset()
  for (let i = 0; i < x.length; i++) x[i] = input.readDoubleLE(at + i * 8)
  const {raw, speed, status} = player.step(x, valid === 1)
  assert(Object.hasOwn(codes, status))
  results.writeDoubleLE(raw, dst)
  results.writeDoubleLE(speed, dst + 8)
  results.writeDoubleLE(codes[status], dst + 16)
}
process.stdout.write(results)
