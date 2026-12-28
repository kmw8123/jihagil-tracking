// Local pipe only. The replay excludes reference labels and station information.
import { createInterface } from 'node:readline'
import assert from 'node:assert/strict'
import { VerticalOnset } from './live.mjs'

function replay(frames, halfSteps) {
  const x = new VerticalOnset()
  return frames.map(([seconds,baseSeconds,heightM,lift]) => {
    if (halfSteps) {
      const between = x.update({seconds:seconds-.25, updated:false})
      assert(!between.onsetDirection && !between.activeDirection && !between.liftOnset)
    }
    const flags = new Set(lift)
    const liftDirection = flags.size === 1 ? lift[0] : 0
    const r = x.update({seconds, updated:true, baseSeconds, heightM, liftDirection})
    return [r.onsetDirection,r.activeDirection,r.liftOnset]
  })
}

for await (const line of createInterface({input:process.stdin})) {
  const frames = JSON.parse(line)
  const result = replay(frames,true)
  const n = Math.floor(frames.length/2)
  assert.deepEqual(result.slice(0,n),replay(frames.slice(0,n),true))
  assert.deepEqual(result,replay(frames,false))
  console.log(JSON.stringify(result))
}
