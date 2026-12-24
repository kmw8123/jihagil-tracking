// Streaming implementation of radio_gate.model.design / accept / blend.
// Inputs are upstream estimates. Neither display is fed back into the base stream.
import {RadioGate} from './receiver.mjs'

const finite = Number.isFinite
const ZERO = [0,0]
const LAGS = [2,6,12,24]
const plus = (a,b) => [a[0]+b[0],a[1]+b[1]]
const minus = (a,b) => [a[0]-b[0],a[1]-b[1]]
const times = (a,k) => [a[0]*k,a[1]*k]
const norm = a => Math.hypot(a[0],a[1])
const distance = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1])
const cap = (a,b) => times(a,Math.min(1,b/Math.max(norm(a),1e-8)))
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]

function check(ok, reason) {
  if (!ok) throw new TypeError(reason)
}

function bank(model) {
  check(model?.format === 1 && model.variant === 'radio_gate' && model.width === 64 &&
    finite(model.bias) && Array.isArray(model.trees) && model.trees.length === 80, 'Invalid model')
  const bias = model.bias
  const trees = []
  for (const tree of model.trees) {
    check(Array.isArray(tree) && tree.length >= 1 && tree.length <= 19, 'Invalid tree size')
    const reached = new Set([0]), nodes = []
    for (const [j,node] of tree.entries()) {
      check(reached.has(j), 'Unreachable node')
      if (finite(node)) {
        nodes.push(node)
        continue
      }
      check(Array.isArray(node) && node.length === 4, 'Invalid split')
      const [col,threshold,left,right] = node
      check(Number.isInteger(col) && col >= 0 && col < 64 && finite(threshold), 'Invalid split field')
      for (const next of [left,right]) {
        check(Number.isInteger(next) && j < next && next < tree.length && !reached.has(next),
          'Invalid child')
        reached.add(next)
      }
      nodes.push([col,threshold,left,right])
    }
    trees.push(nodes)
  }
  return x => {
    let gain = bias
    for (const nodes of trees) {
      let node = nodes[0]
      while (Array.isArray(node)) node = nodes[x[node[0]] <= node[1] ? node[2] : node[3]]
      gain += node
    }
    check(finite(gain), 'Nonfinite model output')
    return gain
  }
}

function vector(a,n) {
  check(Array.isArray(a) && a.length === n, 'Invalid vector length')
  for (const x of a) check(finite(x), 'Invalid vector entry')
  return a.slice()
}

function missing(a,n) {
  if (a === null) return true
  if (!Array.isArray(a) || a.length !== n) return false
  for (const x of a) if (!(x === null || Number.isNaN(x))) return false
  return true
}

function features(now,history,initial,r,pulse) {
  const {z,b,d,v,q,valid,stable,proposal} = now
  const offset = distance(proposal,z)
  const out = [r.age,r.recent,r.count,r.trust,Math.min(60,now.age),
    +valid,q,+stable,now.since,offset,distance(proposal,b),norm(d),norm(v),
    Math.max(0,q)*offset,+pulse[0],+pulse[1]]
  for (const lag of LAGS) {
    // Count events in the last lag ticks. Measure distances over lag increments.
    const anchor = history[Math.max(0,history.length-lag)] ?? now
    const start = history.length >= lag ? anchor.total : initial
    const step = minus(now.u,anchor.u)
    const free = minus(z,anchor.z)
    const adjusted = minus(b,anchor.b)
    for (let k=0;k<3;k++) out.push(now.total[k]-start[k])
    for (let k=3;k<6;k++) out.push(now.total[k]-anchor.total[k])
    out.push(norm(step),distance(free,step),distance(adjusted,step),
      distance(d,anchor.d),dot(d,step)/Math.max(.05,norm(step)),norm(anchor.d))
  }
  const x = new Float32Array(out)
  check(x.length === 64 && x.every(finite), 'Invalid design vector')
  return x
}

export class Tracker {
  #predict
  #threshold
  #receiver = new RadioGate()
  #i = 0
  #t = null
  #begin = 0
  #history = []
  #u = ZERO
  #total = [0,0,0,0,0,0]
  #initial = this.#total
  #shift = ZERO
  #delta = ZERO
  #screen = ZERO
  #point = ZERO
  #last = null
  #x = null

  constructor(doc, threshold=doc?.threshold) {
    check(finite(threshold), 'Invalid threshold')
    this.#predict = bank(doc?.model)
    this.#threshold = threshold
  }

  // Diagnostic copy only. It never supplies input to the next tick.
  get features() { return this.#x?.slice() ?? null }

  push(frame) {
    const {t,pulse,score} = frame
    const v = vector(frame.v,2)
    const base = missing(frame.base,3) ? null : vector(frame.base,3)
    const target = missing(frame.target,2) ? null : vector(frame.target,2)
    check(score === null || score === -Infinity || (finite(score) && target !== null),
      'Finite scores require positions')
    check(Array.isArray(pulse) && pulse.length === 2, 'Expected a pair of receipts')
    const r = this.#receiver.push(t,pulse[0],pulse[1])
    const i = this.#i
    const prev = this.#history.at(-1)
    const reset = !base || !prev?.live || prev.level !== base[2] || Math.abs(t-this.#t-.5)>1e-6
    const live = Boolean(base)
    const z = base ? base.slice(0,2) : ZERO
    const valid = live && finite(score)
    const q = valid ? score : 0
    const proposal = valid ? target : z
    const speed = prev ? distance(z,prev.z) : 0
    const bound = Math.min(.35,.4*speed)
    const stable = !reset && q>.02 && prev.q>.02 &&
      norm(minus(minus(proposal,prev.proposal),v))<=3
    if (reset) {
      this.#begin = i
      this.#history.length = 0
      this.#initial = this.#total
      this.#shift = this.#delta = ZERO
    } else {
      const demand = stable ? times(minus(minus(proposal,z),this.#shift),.5) : times(this.#shift,-.35)
      this.#shift = plus(this.#shift,cap(demand,bound))
    }

    // The speed limits span resets and missing fixes, unlike positional evidence.
    const maxStep = this.#last === null ? Infinity : 1.5*(i-this.#last)
    let b = ZERO
    if (live) {
      const aim = plus(z,this.#shift)
      b = this.#last === null ? aim : plus(this.#screen,cap(minus(aim,this.#screen),maxStep))
      this.#screen = b
    }

    this.#u = plus(this.#u,v)
    const increments = [+stable,Math.max(0,q),+valid,norm(v),speed,prev ? distance(b,prev.b) : 0]
    this.#total = this.#total.map((value,k)=>value+increments[k])
    const d = minus(b,z)
    const since = stable ? 0 : reset ? 100 : Math.min(100,prev.since+1)
    const now = {z,b,d,v,q,proposal,valid,stable,since,age:i-this.#begin,
      u:this.#u,total:this.#total,live,level:base?.[2]}
    this.#x = features(now,this.#history,this.#initial,r,pulse)
    const gain = this.#predict(this.#x)
    const accepted = this.#threshold !== 2 && gain > this.#threshold
    const weight = accepted ? r.scale : 0
    let point = null
    if (live) {
      if (!reset) {
        const goal = times(d,weight)
        this.#delta = plus(this.#delta,cap(minus(goal,this.#delta),bound))
      }
      const aim = plus(z,this.#delta)
      const step = minus(aim,this.#point)
      this.#point = norm(step)<=maxStep+1e-11 ? aim : plus(this.#point,cap(step,maxStep))
      this.#last = i
      point = [...this.#point,base[2]]
    }
    this.#history.push(now)
    if (this.#history.length > LAGS.at(-1)) this.#history.shift()
    this.#i++
    this.#t = t
    return {point,screen:live ? [...b,base[2]] : null,gain,weight,
      enabled:weight>0,accepted,stable,begin:this.#begin,age:r.age,scale:r.scale}
  }
}
