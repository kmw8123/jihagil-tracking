// Offline generation only. No route, target or reference steps are inputs
// to the tracker. The raw grid supplies candidate cells, never test labels.
import {distance, vector, shift} from '../surface.mjs'
import {zones} from '../maps/pc.mjs'
import {validateExit} from './landing.mjs'

// Empty station groups in the original, immutable sixth comparison.
export const gapIds = Object.freeze(['st-1019','st-1813','st-1703','st-1902','st-1018',
  'st-1017','st-1802','st-1407','st-0158'])
const bank = l => l.bankId ?? l.physicalId
const inside = g => g.from.paid === false && g.to.paid === true
const byId = (a,b) => a.directionId < b.directionId ? -1 : a.directionId > b.directionId ? 1 : 0
const height = (a,b) => Math.abs(a[1] - b[1])
const planar = (a,b) => distance(a,b) <= .025 && height(a,b) <= .30

function cell(grid,end) {
  const i = grid.nearest(end.point,.34)
  return i >= 0 && grid.floor(i) === end.floor &&
    distance(grid.xyz(i),end.point) <= grid.pitch * .75 ? i : -1
}

// The same approach pairs and reciprocal fare-free components as maps/pc.
function fareLabels(grid,gates) {
  const seeds = []
  for (const g of gates) {
    if (!inside(g) || !gates.some(h => bank(h) === bank(g) && !inside(h))) continue
    for (const end of [g.from,g.to]) {
      const i = cell(grid,end)
      if (i >= 0) seeds.push([i,end.paid])
    }
  }
  return zones(grid,seeds)
}

// stationFloorLabel is identical to grid.floor in these nine stations.
// Each predecessor is an actual, reciprocal 4-neighbour cell. No diagonal
// corner cut or inferred bridge between disconnected components.
function search(grid,start,fare) {
  const i = cell(grid,start)
  if (i < 0 || fare(i) !== start.paid || grid.manualRun?.[i]) return null
  const {links,wrongWay,cells,data} = grid
  const prev = new Int32Array(data.count).fill(-1)
  const queue = new Int32Array(data.count)
  prev[i] = i
  queue[0] = i
  let head = 0, n = 1
  while (head < n) {
    const u = queue[head++]
    for (let d=0; d<4; d++) {
      const k = 4*u+d, j = links[k]
      if (j < 0 || prev[j] !== -1 || wrongWay?.[k] || grid.manualRun?.[j]) continue
      const reverse = 4*j+(d^1)
      if (links[reverse] !== u || grid.fare[k] || grid.fare[reverse] || fare(j) !== start.paid ||
          grid.floor(j) !== start.floor || Math.abs(cells[4*j+2]/1000-start.point[1]) > .30 ||
          Math.abs(cells[4*j+2]-cells[4*u+2]) > 200) continue
      queue[n++] = j
      prev[j] = u
    }
  }
  return end => {
    let at = cell(grid,end)
    if (at < 0 || prev[at] < 0) return null
    const path = []
    while (at !== i) {
      path.push(grid.xyz(at))
      at = prev[at]
    }
    return path.reverse()
  }
}

function samples(start,...corners) {
  const points = []
  let a = start
  for (const b of corners) {
    const n = Math.ceil(distance(a,b)/.65)
    for (let k=1; k<=n; k++) points.push(k === n ? b.slice() : a.map((v,i) => v+(b[i]-v)*k/n))
    a = b
  }
  return points
}
function compress(start,path,end) {
  const corners = []
  let a = start, d = null
  for (const b of path) {
    const v = vector(a,b)
    const dir = v.map(Math.sign)
    if (d && (dir[0] !== d[0] || dir[1] !== d[1])) corners.push(a)
    d = dir
    a = b
  }
  corners.push(a,end)
  return samples(start,...corners)
}

// Require actual crossing IDs, within the labelled gate traversal segments.
function replay(probe,start,points,paid,bounds=[]) {
  const r = probe(start,points)
  if (!r || r.crossings !== bounds.length || r.paid !== paid || r.hits?.length !== bounds.length ||
      r.points?.length !== points.length || !points.length || !planar(r.point,points.at(-1)) ||
      r.points.some((p,i) => !planar(p,points[i]) || height(p,start.point) > .30)) return null
  for (const [i,[g,first,last]] of bounds.entries()) {
    const hit = r.hits[i]
    if (!hit.bankId || hit.bankId !== bank(g) || !Number.isInteger(hit.index) ||
        hit.index < first || hit.index >= last) return null
  }
  return r
}
function approach(grid,probe,g) {
  const a = g.from, passage = samples(a.point,g.center,g.to.point)
  if (!replay(probe,a,passage,g.to.paid,[[g,0,passage.length]])) return null
  for (const d of [12,8,5,3,1.5,0]) {
    const origin = {point:shift(a.point,a.axis,-d),floor:a.floor,paid:a.paid}
    const i = cell(grid,origin)
    if (i < 0) continue
    origin.point = grid.xyz(i)
    const toGate = samples(origin.point,a.point)
    if (toGate.length && !replay(probe,origin,toGate,a.paid)) continue
    const points = toGate.concat(passage)
    const bounds = [[g,toGate.length,points.length]]
    if (replay(probe,origin,points,g.to.paid,bounds)) return {origin,points,bounds}
  }
  return null
}

// The flat probe rejects level changes by design. For a stair/escalator,
// use the app's underlying walk() on the directed span. No paid crossing,
// transfer, unsupported step or alternate landing is allowed. No flat
// interpolation through a lift shaft is attempted.
function transition(grid,probe,first,second,at) {
  const a = second.from, b = second.to
  const exit = validateExit(probe,second,[])
  if (!exit || !planar(exit.point,b.point) || !planar(at,a.point)) return null
  const i = cell(grid,a), j = cell(grid,b)
  if (i < 0 || j < 0 || !planar(grid.xyz(i),at) && distance(grid.xyz(i),at) > grid.pitch*.75) return null
  const lift = second.kind === 'elevator'
  const h = exit.point[1]-at[1]
  if (Math.sign(h) !== Math.sign(b.point[1]-a.point[1])) return null
  const length = distance(at,exit.point)
  const n = Math.max(6,Math.ceil(Math.max(Math.abs(h)/(lift?.55:.22),length/.55)))
  if (lift) {
    // Interpolate only a synthetic vertical label. Use no horizontal step
    // in the cabin, even in clean profiles with offset door coordinates.
    return Array.from({length:n},(_,k) => ({h:h*(k+1)/n, floor:b.floor,
      point:k+1===n ? exit.point.slice() : [at[0],at[1]+h*(k+1)/n,at[2]], step:[0,0]}))
  }
  if (second.straightProbe !== true || length < .01) return null
  const paid = first.bankIndex
  let w = {i,point:at.slice(),paid,arrived:false}
  const path = []
  for (let k=1; k<=n; k++) {
    const target = at.map((x,r) => x+(exit.point[r]-x)*k/n)
    const [x,z] = vector(w.point,target)
    const next = grid.walk(w,x,z,Math.hypot(x,z))
    if (next.transferred || next.paid !== paid || distance(next.point,target) > .025 ||
        distance(next.point,w.point) > .55+.025 || grid.manualRun?.[next.i]) return null
    const floor = grid.floor(next.i)
    if (floor !== a.floor && floor !== b.floor) return null
    path.push({point:next.point.slice(),floor,h:next.point[1]-at[1],step:vector(w.point,next.point)})
    w = next
  }
  return w.i === j && planar(w.point,exit.point) ? path : null
}

function makeScene(grid,probe,first,second,origin,flat) {
  const truth = [{...origin,point:origin.point.slice(),h:0,step:[0,0]}]
  function push(point,floor,h,category) {
    truth.push({point:point.slice(),floor,h,category,step:vector(truth.at(-1).point,point)})
  }
  function wait(n) {
    const {point,floor,h} = truth.at(-1)
    for (let k=0;k<n;k++) push(point,floor,h,'stop')
  }
  wait(6)
  const base = truth.length
  const crossed = flat.hits.map(hit => base+hit.index)
  for (const p of flat.points) push(p,origin.floor,0,'flat')
  if (second.kind !== 'gate') {
    const leg = transition(grid,probe,first,second,flat.point)
    if (!leg) return null
    for (const q of leg) truth.push({...q,category:second.kind})
    crossed.push(truth.length-1)
    wait(5)
  }
  const end = second.to, last = truth.at(-1)
  if (last.floor !== end.floor || !planar(last.point,end.point)) return null
  if (end.axis) {
    for (const d of [5,3,1.5]) {
      const points = samples(last.point,shift(last.point,end.axis,d))
      const tail = replay(probe,{...end,point:last.point},points,end.paid)
      if (!tail) continue
      for (const p of tail.points) push(p,end.floor,last.h,'flat')
      break
    }
  }
  wait(8)
  if (crossed.length !== 2 || crossed[0] >= crossed[1] ||
      truth.some(q => !Number.isFinite(q.h) || !(Math.hypot(...q.step) <= .65+.025))) return null
  // Final independent pass over the sampled flat positions actually emitted.
  // This rules out reset/snap at a gate and tests optional exit movement.
  const stop = second.kind === 'gate' ? truth.length : truth.findIndex(q => q.category === second.kind)
  const check = probe(origin,truth.slice(0,stop).map(q => q.point))
  if (!check || check.paid !== (second.kind === 'gate' ? end.paid : second.from.paid) ||
      check.crossings !== flat.hits.length || check.hits.length !== flat.hits.length ||
      check.hits.some((hit,i) => hit.index !== crossed[i] || hit.bankId !== flat.hits[i].bankId)) return null
  return {origin,truth,links:[first,second],crossed,settled:crossed.slice()}
}

export function gapAudit(map,probe,grid) {
  const cases = [], rows = []
  if (!gapIds.includes(map.station) || grid.data.station !== map.station ||
      !map.pinned || !map.scene) return {cases,rows}
  const links = map.links.filter(l => l.eligible && l.directionKnown)
  const gates = links.filter(l => l.kind === 'gate').sort(byId)
  const fare = fareLabels(grid,gates)
  for (const gate of gates.filter(inside)) {
    const a = gate.to, d = l => distance(a.point,l.from.point)
    const candidates = links.filter(l => l.from.paid === a.paid && l.from.floor === a.floor &&
      l.physicalId !== gate.physicalId && bank(l) !== bank(gate))
    const level = candidates.filter(l => height(l.from.point,a.point) <= .30)
    const spaced = level.filter(l => d(l) >= 1.5)
    const first = approach(grid,probe,gate)
    const route = spaced.length && search(grid,a,fare)
    const info = {gate:gate.id,inward:inside(gate),entry:!!first,same:candidates.length,
      level:level.length,spaced:spaced.length,inRange:spaced.filter(l => d(l) <= 42).length,
      supported:0,component:0,replayed:0,continuous:0,found:[]}
    rows.push(info)
    if (!route) continue
    spaced.sort((u,v) => Number(u.kind==='gate')-Number(v.kind==='gate') || d(u)-d(v) || byId(u,v))
    for (const second of spaced) {
      const b = second.from
      const j = cell(grid,b)
      if (j < 0 || fare(j) !== a.paid) continue
      info.supported++
      const path = route(b)
      if (!path) continue
      info.component++
      const middle = compress(a.point,path,b.point)
      if (middle.length < 3 || !replay(probe,a,middle,b.paid)) continue
      info.replayed++
      if (!first) continue
      const points = first.points.concat(middle), bounds = first.bounds.slice()
      if (second.kind === 'gate') {
        const passage = samples(b.point,second.center,second.to.point)
        if (!replay(probe,b,passage,second.to.paid,[[second,0,passage.length]])) continue
        bounds.push([second,points.length,points.length+passage.length])
        points.push(...passage)
      }
      const result = replay(probe,first.origin,points,second.to.paid,bounds)
      if (!result) continue
      info.continuous++
      const scene = makeScene(grid,probe,gate,second,first.origin,result)
      if (!scene) continue
      cases.push(scene)
      info.found.push({kind:second.kind,id:second.id,ticks:middle.length,cells:path.length,
        beyond42:d(second)>42})
    }
  }
  return {cases,rows}
}

export function extraChains(map,probe,grid) {
  return gapAudit(map,probe,grid).cases
}
