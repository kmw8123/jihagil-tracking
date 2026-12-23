// Streaming counterpart of history_rank.estimator and survey_mix.portable.
// One tracker per walk. Tick zero is the first opportunity for a grid reading.
const finite = Number.isFinite
const zero = [0, 0]
const plus = (a, b) => [a[0]+b[0], a[1]+b[1]]
const minus = (a, b) => [a[0]-b[0], a[1]-b[1]]
const scale = (a, k) => [a[0]*k, a[1]*k]
const dot = (a, b) => a[0]*b[0]+a[1]*b[1]
const norm = a => Math.hypot(a[0], a[1])
const dist = (a, b) => Math.hypot(a[0]-b[0], a[1]-b[1])
const cap = (a, k) => scale(a, Math.min(1, k/Math.max(1e-8, norm(a))))
const decay = Array.from({length:8}, (_,j) => .9**j)

function check(condition, reason) {
  if (!condition) throw new TypeError(reason)
}

function model(doc) {
  check(doc?.format === 1 && ['route','session','mixed'].includes(doc.variant)
    && doc.width === 64 && finite(doc.bias) && Array.isArray(doc.trees)
    && doc.trees.length === 140, 'Invalid tree bank')
  const trees = []
  for (const tree of doc.trees) {
    check(Array.isArray(tree) && tree.length >= 1 && tree.length <= 31, 'Invalid tree size')
    const reached = new Set([0])
    const copy = []
    for (const [j, node] of tree.entries()) {
      check(reached.has(j), 'Unused node')
      if (finite(node)) {
        copy.push(node)
        continue
      }
      check(Array.isArray(node) && node.length === 4, 'Invalid node')
      const [k,t,l,r] = node
      check(Number.isInteger(k) && k >= 0 && k < 64 && finite(t), 'Invalid split')
      for (const child of [l,r]) {
        check(Number.isInteger(child) && j < child && child < tree.length
          && !reached.has(child), 'Invalid child')
        reached.add(child)
      }
      copy.push([k,t,l,r])
    }
    trees.push(copy)
  }
  const bias = doc.bias
  return features => {
    // Thresholds and the sum stay double precision. Round only estimator inputs.
    const x = new Float32Array(features)
    check(x.length === 64 && x.every(finite), 'Invalid features')
    let sum = bias
    for (const tree of trees) {
      let node = tree[0]
      while (Array.isArray(node)) node = tree[x[node[0]] <= node[1] ? node[2] : node[3]]
      sum += node
    }
    check(finite(sum), 'Invalid prediction')
    return sum
  }
}

function row(a, width) {
  if (a == null) return null
  check(Array.isArray(a) && a.length === width, 'Invalid input width')
  for (const value of a) check(value === null || typeof value === 'number', 'Invalid input value')
  return a.every(finite) ? a.slice() : null
}

function readings(grid, parity) {
  if (grid == null) return []
  check(!parity && Array.isArray(grid) && grid.length <= 8, 'Invalid grid timing or size')
  const cells = []
  for (const cell of grid) {
    const p = row(cell, 3)
    if (p && p[2] > 0) cells.push({p:[p[0],p[1]], q:Math.min(1,p[2])})
  }
  return cells
}

// Project each past second into the current inertial frame. The cell order
// resolves tied votes. Only the ranking uses a separate stable sort.
function clouds(frames, parity, base, u) {
  let winner = base, peak = 0
  const groups = decay.map((age,j) => {
    const frame = frames[frames.length-1-parity-2*j]
    const shift = frame && minus(u,frame.u)
    const cells = frame ? frame.grid.map(({p,q}) => ({p:plus(p,shift),q})) : []
    const top = cells.slice().sort((a,b) => b.q-a.q)
    while (top.length < 3) top.push({p:base,q:0})
    if (top[0].q*age > peak) {
      peak = top[0].q*age
      winner = top[0].p
    }
    return {cells,top,age}
  })
  let mass = 0, sum = zero
  for (const {cells,age} of groups) {
    let weight = 0, vote = winner
    for (const {p,q} of cells) {
      const w = q*q*Math.max(0,1-(dist(p,winner)/4)**2)
      if (w > weight) {
        weight = w
        vote = p
      }
    }
    mass += weight*age
    sum = plus(sum,scale(minus(vote,winner),weight*age))
  }
  return {groups, mass, center:plus(winner,scale(sum,1/Math.max(1e-7,mass)))}
}

function agreement(point, groups) {
  let maxNear = 0, maxBroad = 0, nNear = 0, nBroad = 0
  const windows = [[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0]]
  for (const [i,{cells,top}] of groups.entries()) {
    let near = 0, broad = 0, rival = 0
    for (const {p,q} of cells) {
      const d = dist(p,point)
      near = Math.max(near,q*Math.exp(-.5*(d/2)**2))
      broad = Math.max(broad,q*Math.exp(-.5*(d/5)**2))
      if (d >= 5) rival = Math.max(rival,q)
    }
    maxNear = Math.max(maxNear,near)
    maxBroad = Math.max(maxBroad,broad)
    if (near > .35) nNear++
    if (broad > .35) nBroad++
    const evidence = [near,broad,rival,top[0].q,top[0].q-top[1].q]
    if (i === 0) windows[0] = evidence
    const window = windows[i<3 ? 1 : 2]
    for (let k=0; k<5; k++) window[k] += evidence[k]
  }
  const means = windows.map((w,j) => w.map(x => x/[1,3,5][j]))
  return {means, peaks:[maxNear,maxBroad,nNear,nBroad]}
}

function rank(frames, raw, parity, radio, predict) {
  const now = frames.at(-1)
  const {view:base,u} = now
  const {groups,mass,center} = clouds(frames,parity,base,u)
  const past = [4,12,24].map(t => {
    const ticks = Math.min(t,frames.length-1)
    const frame = frames[frames.length-1-ticks]
    const drift = minus(u,frame.u)
    return {ticks,drift,anchor:plus(frame.view,drift),length:now.path-frame.path}
  })
  const recent = norm(past[0].drift) > .6 ? past[0].drift : past[1].drift
  const direction = scale(recent,1/Math.max(.01,norm(recent)))
  const top = groups[0].top
  const options = [raw, past[0].anchor, past[1].anchor, center,
    top[0].p, top[1].p, top[2].p, ...[1,2,4,7].map(i => groups[i].top[0].p)]
  const control = agreement(base,groups).means
  // Index zero in Python is the unmodified view. A tie keeps the first choice.
  let target = base, gain = 0
  for (const p of options) {
    const offset = dist(p,base)
    if (offset <= .25 || offset >= 100) continue
    const x = []
    function distance(anchor) {
      const d = minus(p,anchor)
      x.push(norm(d),dot(d,direction),Math.abs(d[1]*direction[0]-d[0]*direction[1]))
    }
    distance(base)
    distance(raw)
    distance(center)
    distance(top[0].p)
    for (const {anchor,ticks,length,drift} of past) {
      distance(anchor)
      const slip = minus(anchor,base)
      x.push(norm(drift),norm(drift)/Math.max(.01,length),norm(slip),dot(slip,direction),ticks)
    }
    const {means,peaks} = agreement(p,groups)
    for (const [j,[a,b,rival,rating,margin]] of means.entries()) {
      x.push(a,b,a-control[j][0],b-control[j][1],rival,rating,margin)
    }
    x.push(...peaks,mass,parity,Number(radio))
    const value = predict(x)
    if (value > gain) {
      gain = value
      target = p
    }
  }
  return {gain,target}
}

export class Tracker {
  #predict
  #threshold
  #radio
  #tick
  #latest
  #last
  #frames
  #residual
  #path
  #u
  #target
  #gain
  #active

  constructor(doc, mode) {
    check(['research','phone','external'].includes(mode), 'Unknown mode')
    this.#predict = model(doc)
    this.#threshold = mode === 'research' ? .22 : .12
    this.#radio = mode !== 'phone'
    this.reset()
  }

  get target() { return this.#target.slice() }
  get gain() { return this.#gain }
  get active() { return this.#active }

  reset() {
    this.#tick = -1
    this.#latest = null
    this.#last = this.#residual = this.#u = this.#target = zero
    this.#active = this.#path = this.#gain = 0
    this.#frames = []
  }

  update(raw3, view3, delta2, grid = null) {
    const i = this.#tick+1
    const raw = row(raw3,3), view = row(view3,3), step = row(delta2,2)
    const cells = readings(grid,i%2)
    this.#tick = i
    if (step) {
      this.#u = plus(this.#u,step)
      this.#path += norm(step)
    }
    const previous = this.#frames.at(-1)
    const good = raw && view && step && raw[2] === view[2]
    if (!good || previous?.view[2] !== view[2]) this.#frames = []
    if (good) {
      this.#frames.push({view, grid:cells, u:this.#u, path:this.#path})
      if (this.#frames.length > 25) this.#frames.shift()
    }
    const base = view ? view.slice(0,2) : zero
    if (this.#frames.length < 2) {
      this.#gain = 0
      this.#target = base
      this.#residual = zero
    } else {
      const {gain,target} = rank(this.#frames,raw,i%2,this.#radio,this.#predict)
      if (gain >= this.#threshold && this.#gain >= this.#threshold
          && dist(plus(this.#target,step),target) <= 3) {
        const request = cap(minus(target,base),32)
        const prior = minus(this.#last,previous.view)
        this.#residual = plus(prior,cap(minus(request,prior),.85))
        this.#active++
      } else {
        this.#residual = scale(this.#residual,.85)
      }
      this.#target = target.slice(0,2)
      this.#gain = gain
    }
    if (!view) return null
    // The display limiter spans gaps and floor resets. Evidence never does.
    this.#last = this.#latest === null ? base : plus(this.#last,
      cap(minus(plus(base,this.#residual),this.#last),1.5*(i-this.#latest)))
    this.#latest = i
    return [...this.#last,view[2]]
  }
}
