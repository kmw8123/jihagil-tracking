"""Optional, causal motor-speed prior for the phone-only estimator.

Belt speed is along the incline, positive in either travel direction.
The gyro heading already carries the planar sign. Neither site nor AR is used.
"""
from dataclasses import dataclass
import math
import numpy as np

from . import motion, state


@dataclass(frozen=True)
class Belt:
    mode: str = "walking"
    speed: float = .50
    degrees: float = 30.

    def __post_init__(self):
        if self.mode not in {"fixed", "prior", "sustained", "walking", "axis", "transient"}:
            raise ValueError("Unknown mode")
        if not 0 < self.speed <= 1. or not 0 < self.degrees < 90.:
            raise ValueError("Invalid incline or speed")

    @property
    def horizontal(self):
        return self.speed * math.cos(math.radians(self.degrees))

    @property
    def vertical(self):
        return self.speed * math.sin(math.radians(self.degrees))

    def trace(self, z, slope, head):
        """Use only current and preceding rows on the corresponding clock."""
        size = len(z)
        quiet = np.clip((1.05-z[:,0])/.55, 0., 1.)
        rate = abs(slope)
        weight = quiet * np.clip((rate-.065)/.095, 0., 1.)
        match = np.clip(1.-abs(rate-self.vertical)/(.55*self.vertical), 0., 1.)
        walk = np.zeros(size)
        if self.mode == "fixed":
            return weight, walk
        if self.mode == "prior":
            return weight*match*.5, walk

        keep = np.zeros(size, bool)
        locked = 0
        axis = 0j
        ticks = 0
        for i in range(size):
            sign = np.sign(slope[i])
            # Four successive 0.5 s intervals. Reject fast vertical travel,
            # turns and reversals before interpreting any additional steps.
            if locked and (sign != locked or rate[i] < .5*self.vertical or
                           rate[i] > 3*self.vertical or
                           (axis.conjugate()*head[i]).real < .80):
                locked = 0
            if i >= 3 and not locked:
                w = slice(i-3, i+1)
                if (np.all(quiet[w] >= .60) and np.all(match[w] > .15)
                        and np.all(np.sign(slope[w]) == sign)
                        and abs(head[w].mean()) > .96):
                    locked,axis = sign,head[w].mean()
                    ticks = 0
            if not locked:
                continue
            keep[i] = True
            if quiet[i] >= .60:
                ticks = 0
                continue
            ticks += 1
            # Allow brief walking on a confirmed moving flight, not indefinite
            # carry-over to a subsequent stairway. Demand a step harmonic and
            # corresponding extra vertical motion before adding any distance.
            if ticks > 8:
                locked = 0
                continue
            if self.mode in ("walking","axis","transient") and z[i,18] >= .5 and z[i,16] >= .6:
                walk[i] = (1.-quiet[i])*np.clip((rate[i]/self.vertical-1.15)/.55, 0., 1.)
        return weight*keep*match, walk

    def velocities(self, base, z, slope, head):
        old = state.transport(base,z,abs(slope),np.sqrt(3.))
        passive,active = self.trace(z,slope,head)
        # The learned speed is already ground-relative. Never add the full
        # belt velocity to it. Use a separate estimate for the moving rider.
        extra = np.maximum(abs(slope)-self.vertical,0.) / math.tan(math.radians(self.degrees))
        stride_bound = np.minimum(base, z[:,15]*.5)
        walking = self.horizontal + np.minimum(extra, stride_bound)
        out = old + passive*(self.horizontal-abs(slope).clip(0,.36)*np.sqrt(3.))
        out += active*(walking-out)
        if self.mode == "axis":
            # Keep a circular running mean for each straight flight. Do not
            # share the heading between the immediate and revised clocks.
            out = out.astype(complex)
            total = 0j
            for i in range(len(out)):
                if passive[i]+active[i] <= 0:
                    total = 0j
                    continue
                total += head[i]
                if abs(total)>1.e-8:
                    out[i] *= total/abs(total)*np.conj(head[i])
        return out,passive,active

    def integrate(self, x, u, v, diagnostics=None):
        now = self.velocities(u,x["now"],x["slope"],x["head"])
        late = self.velocities(v,x["late"],x["late"][:,22],x["head"])
        if self.mode == "transient":
            # Until the delayed barometer window is available, extrapolate
            # with the motor prior. Keep the subsequent displacement anchored
            # to measured height. Only relative walking may persist.
            z=x["late"]
            original=state.transport(v,z,z[:,21],np.sqrt(3.))
            late=(np.where(late[2]>0,late[0],original),np.zeros_like(v),late[2])
        if diagnostics is not None:
            # Late pass is eligible only on receipt, 11 ticks after its target.
            diagnostics.update(now_passive=now[1],now_walk=now[2],
                               late_passive=late[1][:-motion.LAG],
                               late_walk=late[2][:-motion.LAG])
        return motion.integrate(x,now[0],late[0])
