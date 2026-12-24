// Private line-oriented differential-test adapter. It never loads or writes files.
import {createInterface} from 'node:readline'
import {Display, YawLive} from './live.mjs'

function replay({stress, start, rows}) {
  const output = {}
  for (const arm of ['replace', 'lowpass', 'brake']) {
    const screen = stress ? new Display(start, arm) : new YawLive(arm)
    output[arm] = rows.map(([x, y, floor, u, v, heading, magnetic], j) => {
      const base = [x, y]
      const target = [u, v]
      const step = stress ? screen.step(base, target, true) :
        screen.step({tick: j+1, base, floor, target, heading, magnetic})
      return [...step.position, +step.held, +(stress || step.active), stress ? floor : step.floor]
    })
  }
  return output
}

const lines = createInterface({input: process.stdin, crlfDelay: Infinity})
try {
  for await (const line of lines) {
    process.stdout.write(JSON.stringify(replay(JSON.parse(line))) + '\n')
  }
} catch {
  // A parse error must not echo a fragment of private input.
  process.exitCode = 1
  lines.close()
}
