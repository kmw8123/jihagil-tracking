// Research session only. App and packaged model bytes remain unchanged.
import { LiftDetector } from '../lift_link/detector.mjs'
import { loadLift } from '../lift_causal/portable.mjs'

export class FreshDetector extends LiftDetector {
  constructor(model) {
    super(model)
    this.latest = -Infinity
  }

  update(ms, packet = {}) {
    const decision = super.update(ms, packet)
    const previous = this.latest
    for (const [t, p] of packet.pressure ?? []) {
      if (p > 0) this.latest = t
    }
    // Leave the detector's previous candidate and the validity window intact.
    if (decision.direction && this.latest <= previous)
      return { ...decision, direction: 0 }
    return decision
  }
}

export async function researchSessions(inertial, pressure) {
  const original = await loadLift(inertial, pressure)
  const reference = original.newSession()
  const fresh = original.newSession()
  fresh.press = new FreshDetector(fresh.press.model)
  return { reference, fresh }
}
