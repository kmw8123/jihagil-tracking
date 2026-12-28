// Research output adapter. Supply consecutive VerticalFeed packets, no map or labels.
const isSign = d => d === 0 || d === -1 || d === 1
const check = ok => { if (!ok) throw RangeError('Expected consecutive vertical observations') }

function extreme(values, d) {
  let best = 0
  for (let i=1;i<values.length;i++)
    if (d * (values[i]-values[best]) >= 0) best = i
  return best
}

function moving(values, d) {
  const n = values.length
  return n >= 5 && d * (values[n-1]-values[n-5]) > .1
}

function trend(values, d) {
  if (!moving(values,d)) return false
  const k = extreme(values, -d)
  const change = d * (values.at(-1)-values[k])
  if (k > values.length-3 || change < 1.5) return false
  let length = 0
  for (let i=k+1;i<values.length;i++) length += Math.abs(values[i]-values[i-1])
  return change >= .7 * length
}

export class VerticalOnset {
  #last = 0
  #base = null
  #window = []
  #trace = []
  #active = 0
  #candidate = 0
  #liftTime = -Infinity
  #lift = 0

  #clearPressure() {
    this.#window = []
    this.#trace = []
    this.#active = this.#candidate = 0
  }

  #pressure(base, y) {
    if (base !== this.#base || y === null) this.#clearPressure()
    this.#base = base
    if (y === null) return 0
    this.#window.push(y)
    if (this.#window.length < 3) return 0
    if (this.#window.length > 3) this.#window.shift()
    const z = [...this.#window].sort((a,b) => a-b)[1]
    let seq = this.#trace
    seq.push(z)
    if (seq.length > 25) seq.shift()
    if (this.#active) {
      const k = extreme(seq,this.#active)
      const tail = seq.slice(-5)
      const reversing = this.#active * (seq[k]-z) >= .65
      const flat = tail.length === 5 && Math.max(...tail)-Math.min(...tail) <= .4
      if (!reversing && !flat) return 0
      seq = this.#trace = reversing ? seq.slice(k) : [z]
      this.#active = this.#candidate = 0
    }
    const d = trend(seq,1) ? 1 : trend(seq,-1) ? -1 : 0
    if (d && this.#candidate === d) {
      this.#active = d
      this.#candidate = 0
      return d
    }
    this.#candidate = d
    return 0
  }

  update(frame) {
    const {seconds,updated,baseSeconds,heightM,liftDirection} = frame
    check(Number.isSafeInteger(seconds*4) && seconds > this.#last &&
      (seconds-this.#last === .25 || (seconds-this.#last === .5 && updated)) &&
      updated === Number.isInteger(seconds*2))
    if (updated) {
      check((baseSeconds === null || (Number.isFinite(baseSeconds) && baseSeconds >= 0 &&
        baseSeconds <= seconds)) && (heightM === null || (Number.isFinite(heightM) &&
        baseSeconds !== null)) && isSign(liftDirection))
    }
    this.#last = seconds
    const out = {seconds, updated, onsetDirection:0, activeDirection:0, liftOnset:0}
    if (!updated) return out
    out.onsetDirection = this.#pressure(baseSeconds,heightM)
    if (this.#active && moving(this.#trace,this.#active)) out.activeDirection = this.#active
    if (liftDirection) {
      if (liftDirection !== this.#lift || seconds-this.#liftTime > 2) out.liftOnset = liftDirection
      this.#liftTime = seconds
      this.#lift = liftDirection
    }
    return out
  }
}
