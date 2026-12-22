"""Retain an established fix until supported motion favours another corridor."""
from math import isfinite
import numpy as np
from route_transfer.online import cap, dot

MODES = {'carry': ('history', 0.), 'rescue': ('temporal', 0.), 'deferred': ('temporal', 18.)}


class Smooth:
    def __init__(self, delay):
        self.delay = delay
        self.reset()

    def reset(self):
        self.last = self.level = self.trial = self.point = None
        self.power = self.hits = 0.
        self.velocity = 0j
        self.missed = 0

    def update(self, z, p, base, step, stale):
        if self.point is not None:
            self.point += step
        if self.trial is not None:
            self.trial += step
        self.hits *= .78
        self.missed += 1
        self.power *= .985-.02*min(1., abs(step))
        best = (0., None)
        for candidate, score in zip(z, p, strict=True):
            evidence = score/(1.+(abs(candidate-base)/(9.+50.*stale))**2)**.35
            if self.point is not None and abs(candidate-self.point) <= 5.:
                evidence *= 1.12
            if evidence > best[0]:
                best = evidence, candidate
        strength, point = best
        if strength > .175:
            if self.point is not None and abs(point-self.point) <= 6.:
                self.point += cap(.32*(point-self.point), 1.1)
                self.power = .7*self.power+.3*strength
                self.missed = 0
                self.trial, self.hits = None, 0.
            else:
                if self.trial is None or abs(point-self.trial) > 4.5:
                    self.trial, self.hits = point, strength
                else:
                    self.hits += strength
                    self.trial += (point-self.trial)*strength/self.hits
                if self.hits > .95+1.3*self.power:
                    self.point, self.power = self.trial, min(1., max(strength, self.hits*.26))
                    self.trial, self.hits = None, 0.
                    self.missed = 0
        if self.missed > 42 or self.power < .08:
            self.point, self.power = None, 0.

    def step(self, row, age, step, z, p):
        if (np.isnan(age) or age < 0. or not isfinite(abs(step)) or not len(p)
                or not np.isfinite(z).all() or not np.isfinite(p).all() or (p < 0.).any()):
            raise ValueError('Invalid input')
        if not np.isfinite(row).all():
            self.reset()
            return np.full(3, np.nan)
        if self.level != row[2]:
            prev = self.last
            self.reset()
            self.last = prev
            self.level = row[2]
        base = complex(*row[:2])
        stale = min(1., max(0., (age-6.-self.delay)/16.))
        self.update(z, p, base, step, stale)
        gain = stale*min(1., max(0., (self.power-.125)/.32))
        target = base
        if self.point is not None:
            target += gain*cap(self.point-base, 48.)
        if self.last is None:
            self.last = base
        # A prior display already limited to 1.5 metres can differ by
        # a few ulps between cumulative and rolling inertial frames. Avoid
        # branching away from that prior, but still apply the physical cap.
        elif not gain and abs(base-self.last) <= 1.5+1.e-9:
            self.velocity = cap(base-self.last, 1.5)
            self.last += self.velocity
        else:
            advance = cap(step, 1.5)
            offset = target-self.last-advance
            move = advance+cap(.24*offset, .96)
            # Attenuate an unsupported screen reversal, preserve a real U-turn.
            if dot(move, self.velocity) < -1.e-9 and (abs(step) < .12 or dot(move, step) < -1.e-9):
                move *= .32
            self.velocity = cap(move, 1.5)
            self.last += self.velocity
        return self.last.real, self.last.imag, self.level


def render(mode, control, age, v, candidates):
    key, delay = MODES[mode]
    state = Smooth(delay)
    return np.asarray([state.step(*r) for r in zip(control, age, v, *candidates[key], strict=True)])
