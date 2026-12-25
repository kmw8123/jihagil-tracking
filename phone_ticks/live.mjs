// Android elapsedRealtimeNanos relative to this walk, not UTC or boot time.
// SessionLog units: m/s² with gravity, rad/s, pressure in Pa. No file or network access.
export const TICK_NS = 250_000_000
const SECOND_NS = 1_000_000_000
const MAX_GRAVITY_AGE_NS = 200_000_000
const check = (condition, reason) => { if (!condition) throw new RangeError(reason) }
const clock = n => Number.isSafeInteger(n) && n >= 0
const finite = n => Number.isFinite(n) && Number.isFinite(Math.fround(n))
const vector = v => Array.isArray(v) || v instanceof Float32Array || v instanceof Float64Array

// Third row of Android SensorManager.getRotationMatrixFromVector.
// SessionLog drops w, native feeds can retain the signed scalar. The optional
// fifth slot is heading accuracy, never a quaternion component.
export function gravityFromRotation(v) {
  check(vector(v) && [3, 4, 5].includes(v.length), 'Expected Android rotation vector')
  let [x, y, z, w] = v
  check([x, y, z].every(finite), 'Invalid rotation axes')
  const xyz2 = x*x + y*y + z*z
  if (v.length === 3) w = Math.sqrt(Math.max(0, 1 - xyz2))
  const n2 = xyz2 + w*w
  check(finite(w) && n2 > .997 && n2 < 1.003, 'Invalid rotation length')
  // Normalize small rounding errors before projecting the device up direction.
  const s = 9.81 / n2
  return [2*s*(x*z - y*w), 2*s*(y*z + x*w), s*(n2 - 2*(x*x + y*y))]
}

function valuesFor(channel, values) {
  if (channel === 'rotation') return gravityFromRotation(values)
  check(vector(values) && values.length === (channel === 'baro' ? 1 : 3) &&
    Array.from(values).every(finite), 'Invalid sensor vector')
  if (channel === 'baro') {
    // Match the downstream Displacement envelope. Native Android hPa must
    // first be converted to the same Pa representation as SessionLog.
    check(values[0] >= 25_000 && values[0] <= 115_000, 'Expected pressure in Pa')
    return [values[0] / 100]
  }
  if (channel === 'gravity') check(Math.hypot(...values) > .1, 'Missing gravity direction')
  return Array.from(values)
}

export class PhoneTicks {
  #accel
  #gravity
  #sources
  #delay
  #end = -1
  #lastGravity = null
  #late = 0
  #unpaired = 0

  // Select exactly one source of acceleration and one of gravity per walk.
  // linear and gravity are native extensions, not recorder CSV channels.
  constructor({acceleration = 'acc', gravity = 'rotation', delayNs = 0} = {}) {
    check(['acc', 'linear'].includes(acceleration) &&
      ['rotation', 'gravity', 'none'].includes(gravity), 'Unknown sensor configuration')
    this.#accel = acceleration
    this.#gravity = gravity
    check(clock(delayNs) && delayNs < TICK_NS, 'Expected delay of less than one tick')
    this.#delay = delayNs
    const names = [acceleration, 'gyro', 'baro']
    if (gravity !== 'none') names.push(gravity)
    this.#sources = new Map(names.map(key => [key, {last: -1, recv: -1, rows: []}]))
  }

  get nextNs() {
    check(this.#sources, 'Closed walk')
    return this.#end < 0 ? TICK_NS : this.#end + TICK_NS
  }

  // Optional publication delay only. A later measurement cannot enter an earlier tick.
  get dueNs() { return this.nextNs + this.#delay }

  get counts() {
    return {late: this.#late, unpaired: this.#unpaired}
  }

  // Before a callback with recv_ns > dueNs, drain the elapsed ticks.
  // An event at exactly dueNs must be delivered before sealing that tick.
  push(event) {
    check(this.#sources, 'Closed walk')
    const {channel, t_ns: t, recv_ns: received, values} = event
    const source = this.#sources.get(channel)
    check(source, 'Unexpected channel')
    check(clock(t) && clock(received) && t <= received, 'Invalid relative nanoseconds')
    check(received <= this.dueNs, 'Process earlier ticks first')
    // Discard after the deadline. Never move an old sample to its receipt time.
    if (t <= this.#end) {
      this.#late++
      return false
    }
    check(t > source.last && received >= source.recv, 'Duplicate or reversed sample')
    const sample = valuesFor(channel, values)
    source.rows.push([t, ...sample])
    source.last = t
    source.recv = received
    return true
  }

  step(dueNs) {
    check(clock(dueNs) && dueNs === this.dueNs, 'Expected next publication time')
    const elapsedNs = this.nextNs
    const take = name => {
      const source = this.#sources.get(name)
      if (!source) return []
      const future = source.rows.findIndex(row => row[0] > elapsedNs)
      if (future >= 0) return source.rows.splice(0, future)
      const result = source.rows
      source.rows = []
      return result
    }
    const gravity = take(this.#gravity)
    let accel = take(this.#accel)
    if (this.#accel === 'linear') {
      // Use only an orientation already measured at the acceleration timestamp.
      let g = this.#lastGravity, j = 0
      const combined = []
      for (const [t, x, y, z] of accel) {
        while (j < gravity.length && gravity[j][0] <= t) g = gravity[j++]
        if (!g || t - g[0] >= MAX_GRAVITY_AGE_NS) {
          this.#unpaired++
          continue
        }
        combined.push([t, x + g[1], y + g[2], z + g[3]])
      }
      accel = combined
      this.#lastGravity = gravity.at(-1) ?? g
      if (this.#lastGravity && elapsedNs - this.#lastGravity[0] >= MAX_GRAVITY_AGE_NS)
        this.#lastGravity = null
    }
    const seconds = rows => rows.map(([t, ...v]) => [t / SECOND_NS, ...v])
    const pressure = seconds(take('baro'))
    this.#end = elapsedNs
    return {seconds: elapsedNs / SECOND_NS, accel: seconds(accel), gyro: seconds(take('gyro')),
      gravity: seconds(gravity), pressure, pressureHpa: pressure.at(-1)?.[1] ?? null}
  }

  // Never reuse an instance across sessions, even for the same device.
  close() {
    this.#lastGravity = null
    this.#sources = null
  }
}
