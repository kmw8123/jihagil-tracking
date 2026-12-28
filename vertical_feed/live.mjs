// Device-only evidence. No map, floor, destination, reference point, or future packet.
import { loadLift } from '../lift_causal/portable.mjs'
import { efficient } from '../door_pressure/efficient.mjs'
import { features } from '../carry_pressure/portable.mjs'

const columns = {accel:4, gyro:4, gravity:4, pressure:2}
const allowed = new Set(['seconds','pressureHpa',...Object.keys(columns)])

function receive(batch, tick) {
  const seconds = tick * .25
  if (!batch || batch.seconds !== seconds || Object.keys(batch).some(k => !allowed.has(k)))
    throw RangeError('Expected the next 250 ms PhoneTicks packet')
  const packet = {}
  for (const [name, width] of Object.entries(columns)) {
    const rows = batch[name] ?? []
    if (!Array.isArray(rows)) throw RangeError('Unexpected sample array')
    let prior = tick === 1 ? -1 : seconds - .25
    packet[name] = rows.map(row => {
      if (!Array.isArray(row) || row.length !== width || !row.every(Number.isFinite) ||
          row[0] < 0 || row[0] <= prior || row[0] > seconds ||
          (name === 'pressure' && (row[1] < 250 || row[1] > 1150)))
        throw RangeError('Expected new sensor samples in seconds and hPa')
      prior = row[0]
      return [...row]
    })
  }
  if (batch.pressureHpa !== undefined &&
      batch.pressureHpa !== (packet.pressure.at(-1)?.[1] ?? null))
    throw RangeError('Inconsistent pressure summary')
  return packet
}

function median(values) {
  const a = [...values].sort((x,y) => x - y)
  return .5 * (a[(a.length - 1) >> 1] + a[a.length >> 1])
}

class Relative {
  constructor() { this.clear() }
  clear() {
    this.samples = []
    this.recent = []
    this.previous = 0
    this.base = this.baseSeconds = this.latest = null
  }

  step(seconds, rows) {
    if (this.latest !== null && (rows[0]?.[0] ?? seconds) - this.latest > 1)
      this.clear()
    if (!rows.length) {
      this.previous = 0
      this.recent = []
      return {pressureReady:false, pressureSeconds:null, baseSeconds:this.baseSeconds,
              heightM:null, deltaM:null, direction:0}
    }
    const y = -8434.5 * Math.log(median(rows.map(v => v[1])) / 1000)
    if (this.recent.length && Math.abs(y - this.recent.at(-1)) > 2.5) this.clear()
    this.latest = rows.at(-1)[0]
    this.samples = this.samples.filter(v => v[0] > seconds - 12).concat(rows)
    this.recent.push(y)
    if (this.recent.length > 5) this.recent.shift()
    const stable = this.recent.slice(-3)
    if (this.base === null && stable.length === 3 && Math.max(...stable) - Math.min(...stable) <= .4) {
      this.base = median(stable)
      this.baseSeconds = seconds
    }
    const profile = features([], [], this.samples)
    const deltaM = profile[24] === 1 ? profile[25] : null
    const sign = Math.sign(deltaM ?? 0)
    // Old pressure changes persist in the 12 s window after a landing.
    // Require compatible change over the last five successive half-seconds.
    const candidate = deltaM !== null && Math.abs(deltaM) >= 1.5 && profile[35]*sign >= .7 &&
      this.recent.length === 5 && sign*(y - this.recent[0]) > .1 ? sign : 0
    const direction = candidate === this.previous ? candidate : 0
    this.previous = candidate
    return {pressureReady:this.base !== null, pressureSeconds:this.latest,
            baseSeconds:this.baseSeconds, heightM:this.base === null ? null : y - this.base,
            deltaM, direction}
  }
}

class Session {
  #model
  #lift
  #relative = new Relative()
  #tick = 0
  #pending = null
  #lastAcc = null
  #last = {pressureReady:false, pressureSeconds:null, baseSeconds:null, heightM:null, deltaM:null}
  #closed = false

  constructor(model) {
    this.#model = model
    this.#lift = model.newSession()
  }
  update(batch) {
    if (this.#closed) throw RangeError('Closed sensor session')
    const packet = receive(batch, this.#tick + 1)
    const seconds = ++this.#tick * .25
    if (this.#tick % 2) {
      this.#pending = packet
      return {...this.#last, seconds, updated:false, direction:0, liftDirection:0, liftEvents:[]}
    }
    const first = this.#pending
    this.#pending = null
    const acc = first.accel.concat(packet.accel)
    const gyro = first.gyro.concat(packet.gyro)
    const pressure = first.pressure.concat(packet.pressure)
    try {
      if (this.#lastAcc !== null && (acc[0]?.[0] ?? seconds) - this.#lastAcc > 1) {
        this.#lift = this.#model.newSession()
        this.#lastAcc = null
      }
      if (acc.length) this.#lastAcc = acc.at(-1)[0]
      const liftEvents = this.#lift.update(1000 * seconds, {acc,gyro,pressure})
      const lifts = new Set(liftEvents.map(v => v.direction))
      const liftDirection = lifts.size === 1 ? liftEvents.at(-1).direction : 0
      this.#last = this.#relative.step(seconds, pressure)
      return {...this.#last, seconds, updated:true, liftDirection, liftEvents}
    } catch (e) {
      this.close()
      throw e
    }
  }
  close() {
    this.#closed = true
    this.#lift = this.#pending = this.#model = null
    this.#relative.clear()
  }
}

// Supply two private byte arrays once. The upstream loader verifies both files.
export async function loadVertical(inertialBytes, pressureBytes) {
  const model = efficient(await loadLift(inertialBytes, pressureBytes))
  return Object.freeze({newSession: () => new Session(model)})
}
