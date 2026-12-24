// In-memory parent-child test pipe. No sensor packet is saved.
import {createInterface} from 'node:readline'
import {Tracker} from './stream.mjs'
const lines = createInterface({input: process.stdin, crlfDelay: Infinity})
let doc
for await (const line of lines) {
  const data = JSON.parse(line)
  if (data.model) {
    doc = data
    process.stdout.write('ready\n')
    continue
  }
  const tracker = new Tracker(doc)
  const fixed = new Tracker(doc, .05)
  const rows = data.map(frame => {
    const out = tracker.push(frame)
    const other = fixed.push(frame)
    return [out.point,out.score,out.index,out.goal,other.point]
  })
  process.stdout.write(JSON.stringify(rows)+'\n')
}
