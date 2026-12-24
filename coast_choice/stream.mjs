// Causal JS equivalent of coast_choice.model.rank / display.
// Retain the unmodified upstream frames only. Corrections never feed the ranker.
const LAGS = [1, 2, 4, 8, 12, 20, 32]
const WINDOW = 2 * LAGS.at(-1)
const ZERO = [0, 0]
const finite = Number.isFinite
const add = (a,b) => [a[0]+b[0], a[1]+b[1]]
const sub = (a,b) => [a[0]-b[0], a[1]-b[1]]
const scale = (a,x) => [a[0]*x, a[1]*x]
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]
const norm = a => Math.hypot(a[0],a[1])
const dist = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1])
const cap = (a,x) => scale(a, Math.min(1,x/Math.max(1e-8,norm(a))))

function check(ok, message) {
  if (!ok) throw new TypeError(message)
}

function predictor(bank) {
  check(bank?.format === 1 && bank.variant === 'coast' && bank.width === 86 &&
    finite(bank.bias) && Array.isArray(bank.trees) && bank.trees.length === 80,
    'Invalid coast model')
  const bias = bank.bias
  const trees = []
  for (const tree of bank.trees) {
    check(Array.isArray(tree) && tree.length > 0 && tree.length <= 19, 'Invalid tree size')
    const reached = new Set([0])
    const nodes = []
    for (const [j,node] of tree.entries()) {
      check(reached.has(j), 'Disconnected tree node')
      if (finite(node)) {
        nodes.push(node)
        continue
      }
      check(Array.isArray(node) && node.length === 4, 'Invalid split')
      const [col,threshold,left,right] = node
      check(Number.isInteger(col) && col >= 0 && col < 86 && finite(threshold),
        'Invalid feature or threshold')
      for (const next of [left,right]) {
        check(Number.isInteger(next) && next > j && next < tree.length && !reached.has(next),
          'Invalid child link')
        reached.add(next)
      }
      nodes.push([col,threshold,left,right])
    }
    trees.push(nodes)
  }
  return values => {
    // As in model.py, quantize the inputs once, never the splits or accumulator.
    const x = new Float32Array(values)
    check(x.length === 86 && x.every(finite), 'Invalid coast features')
    let sum = bias
    for (const nodes of trees) {
      let node = nodes[0]
      while (Array.isArray(node)) node = nodes[x[node[0]] <= node[1] ? node[2] : node[3]]
      sum += node
    }
    check(finite(sum), 'Invalid coast score')
    return sum
  }
}

function vector(x, width) {
  if (x === null) return null
  check(Array.isArray(x) && x.length === width, 'Invalid vector width')
  for (const a of x) check(a === null || typeof a === 'number', 'Invalid vector component')
  return x.every(finite) ? x.slice() : null
}

// Empty cells have weight zero, including in the maximum over all eight cells.
function cells(z,score,odd) {
  if (z == null && score == null) return []
  check(!odd && Array.isArray(z) && Array.isArray(score) && z.length === 8 && score.length === 8,
    'Invalid grid clock or width')
  const grid = []
  for (let k=0;k<8;k++) {
    const p = vector(z[k],2), w = score[k]
    check(w === null || typeof w === 'number', 'Invalid cell score')
    grid.push(p && finite(w) ? {p,w} : {p:ZERO,w:0})
  }
  return grid
}

// Materialize the short-window summaries when the anchor arrives. At lag 32 s
// this avoids retaining another four seconds of raw motion or grid readings.
function summarize(now,history) {
  now.local = [2,8].map(width => {
    const back = Math.min(width, history.length)
    const past = back ? history[history.length-back] : now
    const m = sub(now.u,past.u)
    const c = sub(now.base,past.base)
    return {back,step:norm(m),travel:norm(c),error:sub(m,c)}
  })
}

function support(x,frame,target) {
  const {grid,base} = frame
  if (!grid.length) {
    x.push(0,0,0,0,0,0,0,0)
    return
  }
  const w = grid.map(cell => cell.w)
  x.push(Math.max(...w), ((w[0]+w[1])+(w[2]+w[3]))+((w[4]+w[5])+(w[6]+w[7])))
  for (const width of [2,5]) {
    let now = -Infinity, alt = -Infinity
    for (const cell of grid) {
      const r = dist(cell.p,base)/width
      const a = dist(cell.p,target)/width
      now = Math.max(now,cell.w*Math.exp(-.5*r*r))
      alt = Math.max(alt,cell.w*Math.exp(-.5*a*a))
    }
    x.push(now,alt,alt-now)
  }
}

function features(now,options,k,portion,p) {
  const {anchor,step,move,detour} = options[k]
  const jump = sub(p,now.base)
  const axis = scale(step,1/Math.max(.05,norm(step)))
  const arc = now.length-anchor.length
  const x = [LAGS[k],portion,arc,norm(step),norm(step)/Math.max(.01,arc),
    now.travel-anchor.travel,now.conflict-anchor.conflict,now.shock-anchor.shock,
    norm(move),norm(detour),Math.min(128,now.age)]
  for (const d of [jump,sub(now.s,now.base),sub(now.s,p),sub(anchor.s,anchor.base),
                   sub(now.view,now.base),sub(anchor.view,anchor.base)]) {
    x.push(norm(d),dot(d,axis),Math.abs(d[1]*axis[0]-d[0]*axis[1]))
  }
  for (const option of options) {
    if (option) x.push(1,dist(p,option.projected),dist(now.base,option.projected))
    else x.push(0,0,0)
  }
  for (const frame of [now,anchor]) {
    for (const {back,step,travel,error} of frame.local) {
      x.push(back,step,travel,norm(error),dot(error,jump)/Math.max(.1,norm(jump)))
    }
  }
  support(x,now,p)
  support(x,anchor,sub(p,step))
  return x
}

function rank(now,history,predict) {
  const options = LAGS.map(lag => {
    const anchor = history[history.length-2*lag]
    if (!anchor) return null
    const step = sub(now.u,anchor.u)
    const move = sub(now.base,anchor.base)
    return {anchor,step,move,projected:add(anchor.base,step),detour:sub(step,move)}
  })
  let goal = null, score = null, index = null
  for (let j=0;j<2*LAGS.length;j++) {
    const k = j % LAGS.length
    if (!options[k]) continue
    const portion = j < LAGS.length ? .5 : 1
    const p = add(now.base,scale(options[k].detour,portion))
    const offset = dist(p,now.base)
    if (offset <= .2 || offset > 32) continue
    const gain = predict(features(now,options,k,portion,p))
    // NumPy argmax keeps the first column on a tie, including negative gains.
    if (score === null || gain > score) {
      score = gain
      index = j
      goal = p
    }
  }
  return {goal,score,index}
}

export class Tracker {
  #predict
  #cutoff
  #tick = 0
  #time = null
  #history = []
  #lastTick = null
  #last = ZERO
  #residual = ZERO
  #lastBase = ZERO
  #u = ZERO
  #length = 0
  #travel = 0
  #conflict = 0
  #shock = 0

  constructor(doc, cutoff=doc?.threshold) {
    check(['research','phone'].includes(doc?.mode) && finite(cutoff), 'Invalid mode or cutoff')
    this.#predict = predictor(doc.model)
    this.#cutoff = cutoff
  }

  push(frame) {
    const t = frame?.t
    check(finite(t) && (this.#time === null || this.#time < t), 'Invalid clock')
    const old = vector(frame.old,3), s = vector(frame.s,3)
    const view = vector(frame.view,3), v = vector(frame.v,2)
    const odd = this.#tick % 2
    let grid = cells(frame.z,frame.score,odd)
    const good = old && v && s && s[2] === old[2]
    const prev = this.#history.at(-1)
    const continuous = good && prev && prev.base[2] === old[2] && Math.abs(t-this.#time-.5) <= 1e-6
    if (!continuous) this.#history.length = 0

    // Keep the scalar prefix totals across resets, matching the batch cumsums.
    const base = old ?? ZERO
    const step = good ? v : ZERO
    const move = this.#tick ? sub(base,this.#lastBase) : ZERO
    const error = dist(move,step)
    this.#u = add(this.#u,step)
    this.#length += norm(step)
    this.#travel += norm(move)
    this.#conflict += error
    this.#shock += error*error
    this.#lastBase = base
    this.#time = t

    if (odd && continuous) {
      const shift = sub(this.#u,prev.u)
      grid = prev.grid.map(({p,w}) => ({p:add(p,shift),w}))
    }
    const now = {base,s,view:view ?? ZERO,grid,u:this.#u,length:this.#length,
      travel:this.#travel,conflict:this.#conflict,shock:this.#shock,age:continuous ? prev.age+1 : 0}
    summarize(now,this.#history)
    const choice = rank(now,this.#history,this.#predict)
    if (good) {
      now.goal = choice.goal
      now.score = choice.score
      this.#history.push(now)
      if (this.#history.length > WINDOW) this.#history.shift()
    }

    let point = old
    if (this.#cutoff !== 2) {
      if (!continuous) {
        this.#residual = ZERO
      } else {
        const accept = now.score !== null && prev.score !== null &&
          now.score > this.#cutoff && prev.score > this.#cutoff && now.age > 1 &&
          dist(add(prev.goal,v),now.goal) <= 3
        const desired = accept ? cap(sub(now.goal,base),32) : scale(this.#residual,.85)
        const bound = Math.min(.25,Math.max(.05,.35*norm(move)))
        this.#residual = add(this.#residual,cap(sub(desired,this.#residual),bound))
      }
      if (old) {
        const target = add(base,this.#residual)
        this.#last = this.#lastTick === null ? target :
          add(this.#last,cap(sub(target,this.#last),1.5*(this.#tick-this.#lastTick)))
        this.#lastTick = this.#tick
        point = [...this.#last,old[2]]
      }
    }
    this.#tick++
    return {point:point?.slice() ?? null,score:choice.score,index:choice.index,goal:choice.goal?.slice() ?? null}
  }
}
