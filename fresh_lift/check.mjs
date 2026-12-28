// Offline local verification only. Input and output never contain participant labels.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { researchSessions } from './fresh.mjs'

const inertial = readFileSync(process.argv[2])
const pressure = readFileSync(process.argv[3])

function unpack(value, width) {
  const b = Buffer.from(value, 'base64')
  assert.equal(b.length % (8 * width), 0)
  const result = []
  for (let i = 0; i < b.length; i += width * 8)
    result.push(Array.from({length:width}, (_, j) => b.readDoubleLE(i + j * 8)))
  return result
}

async function replay(row) {
  const sensor = { acc:unpack(row.a,4), gyro:unpack(row.g,4), pressure:unpack(row.p,2) }
  const start = Math.min(...Object.values(sensor).map(v => v[0]?.[0] ?? Infinity))
  const end = Math.max(...Object.values(sensor).map(v => v.at(-1)?.[0] ?? 0))
  const sessions = await researchSessions(inertial, pressure)
  const index = { acc:0, gyro:0, pressure:0 }
  const out = { reference:[], fresh:[] }
  let updates = 0
  for (let t = Math.ceil(start * 2); t <= Math.ceil(end * 2); t++) {
    const packet = {}
    for (const [k,v] of Object.entries(sensor)) {
      const left = index[k]
      while (index[k] < v.length && v[index[k]][0] <= t * .5) index[k]++
      packet[k] = v.slice(left, index[k])
    }
    for (const [k,s] of Object.entries(sessions)) {
      for (const event of s.update(t * 500, packet)) {
        assert.equal(event.deliveredMs, t * 500)
        assert(event.decisionTime <= t * .5 && event.decisionTime >= t * .5 - .5)
        out[k].push([event.decisionTime - start, event.direction])
      }
    }
    updates++
  }
  return { out, updates }
}

for await (const line of createInterface({input:process.stdin}))
  console.log(JSON.stringify(await replay(JSON.parse(line))))
