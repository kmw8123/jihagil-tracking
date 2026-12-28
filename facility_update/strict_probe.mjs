import {pcProbe} from './pc_surface.mjs'
import {surface} from './surface.mjs'

// Observe accepted movements in the original probes. Do not change their
// subdivision, rounding, fare state, collision checks or return-on-failure.
function trace(makeProbe) {
  return (start, path) => {
    const hits = []
    let index = -1
    function* indexed() {
      for (const p of path) {
        index++
        yield p
      }
    }
    const probe = makeProbe((matches, end) => {
      // Even if the engine resolves coincident banks by array order, the
      // crossing itself must identify a unique physical passage. Keep an
      // unresolved change in the count, never substitute a nearby bank.
      const hit = matches.length === 1 ? matches[0] : null
      hits.push({bankId: hit?.bankId ?? null, index, point: (hit?.point ?? end).slice()})
    })
    const result = probe(start, indexed())
    if (!result || hits.length !== result.crossings) return null
    return {...result, hits}
  }
}

const mix = (a, b, t) => a.map((x, i) => x + t * (b[i] - x))
const along = (p, c, [x, z]) => (p[0] - c[0]) * x + (p[2] - c[2]) * z
const side = (p, c, [x, z]) => (p[0] - c[0]) * z - (p[2] - c[2]) * x
const depth = v => Math.abs(v) < 1e-9 ? 0 : v

// physicalWalk.ts offset() and StationSurface.walk(). The paid index
// identifies an entry, but is the OLD entry bank on the way out.
function pcIntersection(p, q, b) {
  const {lane, normal} = b
  if (Math.abs(q[1] - lane[1]) > .32 || Math.abs(q[0] - lane[0]) > 10 ||
      Math.abs(q[2] - lane[2]) > 10) return null
  const a = depth(along(p, lane, normal)), f = depth(along(q, lane, normal))
  if ((a < 0) === (f < 0)) return null
  const t = -a / (f - a)
  const l = side(p, lane, normal), r = side(q, lane, normal)
  const u = l + (r - l) * t
  const span = [side(b.a, lane, normal), side(b.b, lane, normal), 0]
  if (u < Math.min(...span) - .03 || u > Math.max(...span) + .03) return null
  if (b.posts) {
    if (!b.posts.some((left, j) => u > left + .115 && u < b.posts[j + 1] - .115)) return null
  } else {
    const slot = b.body === undefined ? Math.round(u / 1.12) : 0
    if (Math.abs(u - slot * 1.12) > (b.width ?? .84) / 2) return null
  }
  return {entering: f >= 0, point: mix(p, q, t)}
}

function gates(map) {
  return map.links.filter(l => l.kind === 'gate')
}
function directed(g, floor, before, after) {
  return g.from.floor === floor && g.to.floor === floor &&
    g.from.paid === before && g.to.paid === after
}

export function strictPC(app, data, map) {
  const links = gates(map)
  const level = i => {
    const p = data.xyz(i)
    return app.stationFloorLabel(data.data.station, data.floor(i), p[1], p[2])
  }
  return trace(record => pcProbe(app, {
    data: data.data, pitch: data.pitch,
    nearest: (...a) => data.nearest(...a),
    floor: i => data.floor(i), xyz: i => data.xyz(i),
    walk(w, ...args) {
      const m = data.walk(w, ...args)
      const before = w.paid >= 0, after = m.paid >= 0
      if (before !== after) {
        const choices = []
        const floor = level(w.i)
        for (const [id, b] of data.data.gates.entries()) {
          const hit = pcIntersection(w.point, m.point, b)
          if (!hit) continue
          const matches = links.filter(g => g.bankIndex === id && directed(g, floor, before, after))
          const ok = hit.entering === after && (!after || m.paid === id) &&
            level(m.i) === floor && matches.length === 1
          // Include unregistered/overlapping raw spans even when the exported
          // map omitted one of them. A table-order winner is not evidence.
          choices.push({bankId: ok ? matches[0].bankId : null, point: hit.point})
        }
        record(choices, m.point)
      }
      return m
    }
  }))
}

function mobileIntersection(p, q, g) {
  const axis = g.from.axis, c = g.center
  if (!axis || !c || !(g.effectiveWidth > 0)) return null
  const a = along(p, c, axis), b = along(q, c, axis)
  if (!(b > a)) return null
  const t = -a / (b - a)
  if (g.laneOffsetsM) {
    // interchange.ts keeps the old fare on the plane. The two offset
    // passages belong to the same bank as the centreline.
    if (a > 1e-7 || b < 1e-7 || b - a < 1e-8) return null
  } else {
    // stationFareZones.ts walkFareStep() can change zones at either end
    // of a step, including transfers between two nonempty string zones.
    if (b - a < 1e-9 || t < -1e-7 || t > 1 + 1e-7 ||
        Math.abs(p[1] - g.from.point[1]) > .6 || Math.abs(q[1] - g.to.point[1]) > .6) return null
  }
  const point = mix(p, q, Math.max(0, Math.min(1, t)))
  const u = side(point, c, axis)
  const limit = g.effectiveWidth / 2 + (g.laneOffsetsM ? 0 : 1e-4)
  if (!(g.laneOffsetsM ?? [0]).some(offset => Math.abs(u - offset) <= limit)) return null
  return {bankId: g.bankId, point}
}

export function strictMobile(cfg, map) {
  const links = gates(map)
  return trace(record => surface({
    probe(start) {
      const local = cfg.probe(start)
      return {
        point: local.point, paid: () => local.paid(),
        walk(p, goal, floor) {
          const before = local.paid()
          const q = local.walk(p, goal, floor)
          if (!q) return q
          const after = local.paid()
          if (before !== after) {
            const matches = []
            for (const g of links) {
              if (!directed(g, floor, before, after)) continue
              const hit = mobileIntersection(p, q, g)
              if (hit) matches.push(hit)
            }
            record(matches, q)
          }
          return q
        }
      }
    }
  }))
}
