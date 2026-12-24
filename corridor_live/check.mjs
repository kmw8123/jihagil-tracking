// Private streaming test adapter. One local request per walk and setting.
import {createInterface} from 'node:readline'
import {CorridorLive} from './live.mjs'

function replay(rows) {
  const controller = new CorridorLive()
  return rows.map(([base,previous,candidate,delta,quality],i) => {
    const r=controller.step({tick:i+1,base,previous,candidate,delta,quality})
    return [...r.follow,...r.damped,+r.held]
  })
}

const lines = createInterface({input:process.stdin, crlfDelay:Infinity})
try {
  for await (const line of lines) {
    process.stdout.write(JSON.stringify(replay(JSON.parse(line)))+'\n')
  }
} catch {
  // Never include a fragment of private input in an error.
  process.exitCode=1
  lines.close()
}
