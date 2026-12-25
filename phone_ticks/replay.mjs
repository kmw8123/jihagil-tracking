// Receipt-ordered local replay. Report counts only, never traces or raw samples.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {createInterface} from 'node:readline'
import {PhoneTicks} from './live.mjs'
import {InputStream} from '../imu_bridge/input.mjs'
import {Pace, decode} from '../stride_bridge/live.mjs'

function loadModel(file) {
  const {model} = JSON.parse(readFileSync(new URL('../stride_bridge/agreement.json', import.meta.url)))
  const bytes = readFileSync(file)
  if (createHash('sha256').update(bytes).digest('hex') !== model.sha256)
    throw Error('Unexpected offline model')
  return new Pace(decode(bytes))
}

async function run() {
  const pace = process.argv[2] ? loadModel(process.argv[2]) : null
  const input = createInterface({input:process.stdin, crlfDelay:Infinity})
  // Heading is arbitrary in this diagnostic. Neither start position nor goal is needed.
  const stream = new InputStream(0)
  const report = {ticks:0, usable:0, missing:0, withPressure:0,
    input:{acc:0, gyro:0, rotation:0, baro:0},
    used:{accel:0, gyro:0, gravity:0, pressure:0},
    speed:pace ? {moving:0, stopped:0, missing:0} : null}
  let source, end = false, lastReceipt = 0
  function step() {
    const batch = source.step(source.dueNs)
    for (const name of Object.keys(report.used)) report.used[name] += batch[name].length
    if (batch.pressureHpa !== null) report.withPressure++
    const {x, ok, heading} = stream.step(batch)
    if (x.length !== 24 || !x.every(Number.isFinite) ||
        (ok ? !Number.isFinite(heading) : heading !== null)) throw Error('Invalid features')
    report.ticks++
    if (ok) report.usable++
    else report.missing++
    if (pace) {
      const {speed, status} = pace.step(x, ok)
      if (!Number.isFinite(speed) || (!ok && (speed !== 0 || status !== 'missing')))
        throw Error('Invalid speed')
      report.speed[status]++
    }
  }
  for await (const line of input) {
    const row = JSON.parse(line)
    if (end) throw Error('Unexpected record after end')
    if (!source) {
      if (!['rotation','none'].includes(row.gravity)) throw Error('Missing start')
      source = new PhoneTicks({gravity:row.gravity, delayNs:row.delay_ns})
      continue
    }
    const done = Object.hasOwn(row, 'end_ns')
    const now = done ? row.end_ns : row.recv_ns
    if (!Number.isSafeInteger(now) || now < lastReceipt) throw Error('Invalid receipt clock')
    lastReceipt = now
    if (done) {
      // No additional callbacks after stop. Wait out any publication delay in
      // virtual time, producing exactly floor(duration_ns / 250 ms) outputs.
      while (source.nextNs <= now) step()
      end = true
      source.close()
      continue
    }
    if (!Object.hasOwn(report.input, row.channel)) throw Error('Unexpected channel')
    while (source.dueNs < now) step()
    report.input[row.channel]++
    source.push(row)
  }
  if (!end) throw Error('Missing end')
  const {late} = source.counts
  const total = obj => Object.values(obj).reduce((a,b)=>a+b,0)
  const partial = total(report.input) - total(report.used) - late
  if (partial < 0) throw Error('Inconsistent counts')
  return {...report, late, partial}
}

try {
  console.log(JSON.stringify(await run()))
} catch {
  // A parser exception may contain the source line. Do not echo it.
  process.exitCode = 1
}
