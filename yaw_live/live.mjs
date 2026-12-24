// Half-second display logic. No dependencies or paths, no callback history.
const arms = new Set(['replace', 'lowpass', 'brake'])

function requireValue(ok) {
  if (!ok) throw new RangeError('Invalid half-second display input')
}

function point(p) {
  requireValue(Array.isArray(p) && p.length === 2 &&
               Number.isFinite(p[0]) && Number.isFinite(p[1]))
}

function validArm(arm) {
  requireValue(arms.has(arm))
  return arm
}

export function missing(tick, seenHeading, seenMagnetic) {
  requireValue(Number.isSafeInteger(tick) && tick >= 1 &&
               typeof seenHeading === 'boolean' && typeof seenMagnetic === 'boolean')
  return tick >= 12 && !seenHeading && !seenMagnetic
}

// A single display trajectory, also used for the always-active stress comparison.
export class Display {
  #arm
  #x
  #y
  #dx = 0
  #dy = 0

  constructor(initial, arm) {
    point(initial)
    this.#arm = validArm(arm)
    this.#x = initial[0]
    this.#y = initial[1]
  }

  step(base, target, active) {
    requireValue(typeof active === 'boolean')
    point(base)
    if (active) point(target)
    const source = active ? target : base
    let dx = source[0] - this.#x
    let dy = source[1] - this.#y
    if (active && this.#arm === 'lowpass') {
      dx *= .55
      dy *= .55
    }
    const length = Math.hypot(dx, dy)
    const prior = Math.hypot(this.#dx, this.#dy)
    requireValue(Number.isFinite(length))
    const held = active && this.#arm === 'brake' && prior > .1 && length > .1 &&
      this.#dx * dx + this.#dy * dy < -.5 * prior * length
    if (held) {
      dx = dy = 0
    } else if (length > 1.5) {
      const gain = 1.5 / length
      dx *= gain
      dy *= gain
    }
    this.#x += dx
    this.#y += dy
    this.#dx = dx
    this.#dy = dy
    return {position: [this.#x, this.#y], held}
  }
}

// One instance per walk. tick 1 is t0 + 0.5 s. Observation flags represent
// callbacks received through THIS tick, including pre-start events in tick 1.
export class YawLive {
  #arm
  #tick = 0
  #heading = false
  #magnetic = false
  #screen

  constructor(arm) {
    this.#arm = validArm(arm)
  }

  step({tick, base, floor, target, heading, magnetic}) {
    requireValue(tick === this.#tick + 1 && Number.isFinite(floor) &&
                 typeof heading === 'boolean' && typeof magnetic === 'boolean')
    const h = this.#heading || heading
    const m = this.#magnetic || magnetic
    const active = missing(tick, h, m)
    const screen = this.#screen ?? new Display(base, this.#arm)
    const output = screen.step(base, target, active)
    this.#tick = tick
    this.#heading = h
    this.#magnetic = m
    this.#screen = screen
    return {...output, active, floor}
  }
}
