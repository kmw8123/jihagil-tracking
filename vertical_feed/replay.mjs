// Local label-free pipe for recorded Android callbacks.
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import assert from 'node:assert/strict'
import { PhoneTicks } from '../phone_ticks/live.mjs'
import { loadVertical } from './live.mjs'

const model = await loadVertical(readFileSync(process.argv[2]),readFileSync(process.argv[3]))
const kinds = {1:'acc',4:'gyro',6:'baro'}
let feed, phone, frames, end, events
function step() {
  const b = phone.step(phone.dueNs)
  const v = feed.update(b)
  assert.equal(v.updated, Number.isInteger(b.seconds * 2))
  if (v.updated) {
    assert(v.liftEvents.every(e => e.decisionTime <= b.seconds && e.deliveredMs === b.seconds * 1000))
    frames.push([v.seconds,v.baseSeconds,v.heightM,v.direction,
                 v.liftEvents.map(e => e.direction)])
  } else assert(!v.direction && !v.liftDirection && !v.liftEvents.length)
}
for await (const line of createInterface({input:process.stdin})) {
  if (line === 'start') {
    phone = new PhoneTicks({gravity:'none'})
    feed = model.newSession()
    frames = []
    end = events = 0
  } else if (line === 'end') {
    while (phone.dueNs <= end) step()
    console.log(JSON.stringify({frames,events,late:phone.counts.late}))
    feed.close()
    phone.close()
  } else {
    const data = Buffer.from(line, 'base64')
    assert.equal(data.length%48,0)
    for(let i=0;i<data.length;i+=48){
      const t = data.readDoubleLE(i)
      const recv = data.readDoubleLE(i+8)
      const kind = data.readDoubleLE(i+16)
      assert(recv>=end && t<=recv)
      while (phone.dueNs < recv) step()
      const x = data.readDoubleLE(i+24)
      const values = kind === 6 ? [100*x] : [x,data.readDoubleLE(i+32),data.readDoubleLE(i+40)]
      phone.push({channel:kinds[kind],t_ns:t,recv_ns:recv,values})
      end = recv
      events++
    }
  }
}
