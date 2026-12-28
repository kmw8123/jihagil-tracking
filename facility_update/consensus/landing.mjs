import {distance, signedLevel} from '../surface.mjs'

// Only the station's registered, directed observation links are inputs here.
// This checks a candidate landing, not the identity or operation of a vehicle.
const types = new Set(['stairs', 'escalator', 'elevator'])
const fares = new Set([false, true, 'outside', 'line2', 'shinbundang'])
const xyz = p => Array.isArray(p) && p.length === 3 &&
  Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2])
const level = end => typeof end?.floor === 'string' && /^(G|B[1-9]\d*|[1-9]\d*F)$/.test(end.floor)
  ? signedLevel(end.floor) : NaN
const support = s => s === undefined || (s?.grounded === true && s.roundTrip === true)
function registered(l) {
  if (!types.has(l?.kind) || l.eligible !== true || l.directionKnown !== true ||
      l.simulationOnly || l.provenance === 'inferred' || !support(l.fromSupport) ||
      !support(l.toSupport)) return false
  const {from: a, to: b} = l
  if (!xyz(a?.point) || !xyz(b?.point) || !fares.has(a.paid) || a.paid !== b.paid) return false
  const floors = level(b) - level(a), dy = b.point[1] - a.point[1]
  if (!Number.isSafeInteger(floors) || !Number.isFinite(dy) || !(floors * dy > 0)) return false
  const direction = dy > 0 ? 'up' : 'down'
  return (l.direction === undefined || l.direction === direction) &&
    (l.kind !== 'escalator' || l.modelOperation == null || l.modelOperation === direction)
}

function replay(probe, start, path) {
  const q = probe(start, path)
  if (!q || q.paid !== start.paid || q.crossings !== 0 ||
      (q.floor !== undefined && q.floor !== start.floor) ||
      (q.hits !== undefined && (!Array.isArray(q.hits) || q.hits.length)) ||
      !Array.isArray(q.points) || q.points.length !== path.length || !xyz(q.point)) return null
  for (let i = 0; i < path.length; i++) {
    const p = q.points[i]
    if (!xyz(p) || distance(p, path[i]) > .025 || Math.abs(p[1] - start.point[1]) > .30 ||
        Math.abs(p[1] - q.points[0][1]) > .30) return null
  }
  if (distance(q.point, q.points.at(-1)) > 1e-6 ||
      Math.abs(q.point[1] - q.points.at(-1)[1]) > 1e-6) return null
  return q.point.slice()
}

// surface(interchangeConfig) does not call engine.walk for a zero-length
// segment. Exercise the real collision engine both away from and back to
// the exact door, in a disposable probe. Never add this to the sensor tail.
function supported(probe, start) {
  const [x, y, z] = start.point
  for (let k = 0; k < 8; k++) {
    const t = k * Math.PI / 4
    const near = [x + .05 * Math.cos(t), y, z + .05 * Math.sin(t)]
    const p = replay(probe, start, [start.point, near, start.point])
    if (p && distance(p, start.point) <= .001) return true
  }
  return false
}

// Input is in the local map frame. tail contains only *post-arrival*
// 500 ms horizontal displacements, including any actual stationary ticks.
// The separation of two lift doors is not an observed walking displacement.
export function validateExit(probe, link, tail) {
  if (typeof probe !== 'function' || !registered(link) || !Array.isArray(tail)) return null
  const {floor, paid, point} = link.to
  const start = {floor, paid, point: point.slice()}
  const path = [start.point.slice()]
  for (const v of tail) {
    if (!Array.isArray(v) || v.length !== 2 ||
        !Number.isFinite(v[0]) || !Number.isFinite(v[1])) return null
    const d = Math.hypot(...v)
    if (d > 1.5) return null
    // Replaying the same target against a rounded grid cell can otherwise
    // make a stationary tick request a second tiny correction.
    if (d === 0) continue
    // Retain each turn, even out-and-back. Validate intermediate cells
    // against the original floor and fare, not only the final endpoint.
    const p = path.at(-1), n = Math.max(1, Math.ceil(d / .10))
    for (let j = 1; j <= n; j++) {
      const next = [p[0] + v[0] * j / n, p[1], p[2] + v[1] * j / n]
      if (!xyz(next)) return null
      path.push(next)
    }
  }
  if (!supported(probe, start)) return null
  const reached = replay(probe, start, path)
  return reached ? {point: reached, floor, paid} : null
}
