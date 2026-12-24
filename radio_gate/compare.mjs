// Each input line contains one complete walk, independent of all other lines.
import {once} from 'node:events'
import {createInterface} from 'node:readline'
import {RadioGate} from './receiver.mjs'

const lines = createInterface({input:process.stdin,crlfDelay:Infinity})
for await (const line of lines) {
  const walk = JSON.parse(line)
  if (!Array.isArray(walk)) throw new TypeError('Expected an array of frames')
  const gate = new RadioGate()
  const rows = walk.map(frame => {
    if (!Array.isArray(frame) || frame.length !== 3) throw new TypeError('Expected three fields')
    return gate.push(...frame)
  })
  if (!process.stdout.write(JSON.stringify(rows)+'\n')) await once(process.stdout,'drain')
}
