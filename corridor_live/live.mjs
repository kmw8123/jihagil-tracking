// Causal, constant-space display controllers. One step per completed 500 ms.
function check(ok) {
  if (!ok) throw new RangeError('Expected a complete corridor frame in tick order')
}

function vector(row, n) {
  if (row === null) return Array(n).fill(null)
  check(Array.isArray(row) && row.length === n)
  const out = []
  for (const x of row) {
    check(x === null || typeof x === 'number')
    out.push(Number.isFinite(x) ? x : null)
  }
  return out
}

const valid = p => p.every(Number.isFinite)
const plus = ([x,y], [a,b]) => [x+a,y+b]
const minus = ([x,y], [a,b]) => [x-a,y-b]
const times = ([x,y], k) => [k*x,k*y]
const length = ([x,y]) => Math.hypot(x,y)
const cap = (v, limit) => times(v, Math.min(1, limit / Math.max(length(v), 1e-8)))
const speed = (z, previous, elapsed) => cap(minus(z, previous), 1.5*elapsed)

function strong([mass,competitor,,evidence,top]) {
  return [mass,competitor,evidence,top].every(Number.isFinite) &&
    mass > .40 && competitor < .46 && evidence > .024 && evidence > .22*top
}

export class Follow {
  #tick = 0
  #floor = null
  #history = []
  #anchor = null
  #until = -1
  #shift = [0,0]
  #travel = [0,0]
  #shown = null
  #last = -1

  #reset() {
    this.#history.length = 0
    this.#anchor = null
    this.#until = -1
    this.#shift = [0,0]
    this.#travel = [0,0]
  }

  #observe(candidate, quality) {
    const reliable = strong(quality)
    this.#history.push(reliable ? candidate : null)
    if (this.#history.length > 6) this.#history.shift()
    if (!reliable) return false
    let count = 0, x = 0, y = 0
    for (const a of this.#history) {
      if (a && length(minus(a, candidate)) <= 4) {
        count++
        x += a[0]
        y += a[1]
      }
    }
    if (count < 4) return false
    this.#anchor = [.5*candidate[0]+.5*x/count, .5*candidate[1]+.5*y/count]
    this.#until = this.#tick+6
    return true
  }

  step({tick, base, previous, candidate, delta, quality}) {
    check(Number.isSafeInteger(tick) && tick === this.#tick + 1)
    const here = vector(base,3)
    const old = vector(previous,3)
    const alt = vector(candidate,3)
    const v = vector(delta,2)
    const q = vector(quality,6)
    const ok = valid(here) && valid(old) && valid(alt) && valid(v) &&
      here[2] === old[2] && here[2] === alt[2]
    if (!ok || here[2] !== this.#floor) this.#reset()
    this.#tick = tick
    this.#floor = here[2]
    let accepted = false, active = false
    // Preserve the gap. The next drawable frame gets its full elapsed speed budget.
    if (!valid(here)) return {position:here, accepted, active}
    let goal = here
    if (ok) {
      this.#travel = plus(this.#travel, v)
      accepted = this.#observe(minus(alt, this.#travel), q)
      active = this.#anchor !== null && tick <= this.#until
      const raw = active ? minus(plus(this.#anchor, this.#travel), here) : [0,0]
      const target = times(cap(raw,38),.81)
      this.#shift = plus(this.#shift,cap(times(minus(target,this.#shift),.42),.85))
      if (target[0] === 0 && target[1] === 0 && length(this.#shift) < .01)
        this.#shift = [0,0]
      goal = plus(here,this.#shift)
    }
    this.#shown = this.#shown === null ? here.slice(0,2) :
      plus(this.#shown, speed(goal,this.#shown,tick-this.#last))
    this.#last = tick
    return {position:[...this.#shown,here[2]], accepted, active}
  }
}

export class Damp {
  #tick = 0
  #last = -1
  #point = null
  #floor = null
  #velocity = [0,0]

  step(tick, row) {
    check(Number.isSafeInteger(tick) && tick === this.#tick + 1)
    const p = vector(row,3)
    this.#tick = tick
    if (!valid(p)) {
      this.#velocity = [0,0]
      return {position:p, held:false}
    }
    let held = false
    if (this.#point === null) {
      this.#point = p.slice(0,2)
    } else {
      const v = speed(p,this.#point,tick-this.#last)
      const last = this.#velocity
      const a = length(last), b = length(v)
      held = tick === this.#last+1 && p[2] === this.#floor && a > .1 && b > .1 &&
        last[0]*v[0]+last[1]*v[1] < -.5*a*b
      this.#velocity = held ? [0,0] : v
      this.#point = plus(this.#point,this.#velocity)
    }
    this.#last = tick
    this.#floor = p[2]
    return {position:[...this.#point,p[2]], held}
  }
}

export class CorridorLive {
  #follow = new Follow()
  #damp = new Damp()

  step(frame) {
    const {position:follow, active, accepted} = this.#follow.step(frame)
    const {position:damped, held} = this.#damp.step(frame.tick, follow)
    return {follow, damped, active, accepted, held}
  }
}
