"""Learn switchback pitch and slowly varying pressure bias from past turns only."""
import numpy as np
from tracking import motion
from perfloc_source import height


def fit(sequence):
    """Fit z_i = pitch * signed_flights_i + bias_i from measured turn samples.

    A time-local intercept and a slope absorb drift. The scale prior is the
    median observed change excluding the launch interval, never a known height.
    """
    time, n, z = np.asarray(sequence, dtype=float).T
    if len(time) < 3 or (np.diff(time) <= 0).any() or not np.all(abs(np.diff(n)) == 1):
        raise ValueError('Need at least three time-ordered turns')
    age = (time-time[-1]) / 60.
    pitch = np.median(abs(np.diff(z)))
    design = np.c_[n, np.ones(len(n)), age]
    base = np.exp(age / 3.)
    # Ridge on pitch and drift per minute; robust weights bound bad turns.
    reg = np.diag([2., .02, 1.])
    weight = base
    for _ in range(4):
        A = design.T * weight
        w = np.linalg.solve(A @ design + reg, A @ z + reg @ [pitch, 0., 0.])
        weight = base * np.minimum(1., .45 / np.maximum(abs(z - design @ w), 1.e-6))
    return w


class Switchback:
    """Consumes exactly one 0.5 s tick per update. No marker or end time."""
    def __init__(self, limit=.16):
        self.limit = float(limit)
        self.high = False
        self.idx = 0
        self.last = 0
        self.turns = []
        self.samples = []
        self.history = []
        self.events = []
        self.origin = self.bias = self.target = 0.
        self.reliable = True

    def update(self, z, turn, valid):
        self.idx += 1
        self.turns = (self.turns + [float(turn) if valid else 0.])[-8:]
        self.samples = (self.samples + [float(z)])[-5:]
        if not valid or not np.isfinite(z):
            self.reliable = False
        if self.idx - self.last > 60:
            self.history.clear()
        # A continuous turn must first leave the angular window to re-arm.
        high = abs(sum(self.turns)) > np.deg2rad(120.)
        if (high and self.idx-self.last >= 10 and not self.high
                and np.isfinite(self.samples).all()):
            value = float(np.median(self.samples))
            dt = (self.idx - self.last) * .5
            delta = value - (self.history[-1][2] if self.history else 0.)
            if self.history and (not self.reliable or not .75 <= abs(delta) <= 3.2):
                self.history.clear()
            if not self.history:
                # Starting immediately on a flight is only one possible origin.
                # Later bouts use their first turn as a LOCAL zero.
                launch = self.last == 0 and dt <= 30. and self.reliable and .2 <= abs(value) <= 3.2
                n = int(np.sign(value)) if launch else 0
                self.origin = 0. if launch else value - self.bias
            else:
                n = self.history[-1][1] + int(np.sign(delta))
            self.history.append((self.idx*.5, n, value))
            self.history = self.history[-48:]
            self.last = self.idx
            self.reliable = True
            if len(self.history) >= 3:
                pitch, intercept, _ = fit(self.history)
                if .9 <= pitch <= 3. and abs(intercept-self.origin-self.bias) <= 2.5:
                    self.target = float(np.clip(intercept-self.origin, -5., 5.))
                    self.events.append((self.idx, float(pitch), self.target))
        self.high = high
        self.bias += float(np.clip(self.target-self.bias, -self.limit, self.limit))
        return z - self.bias


def correct(z, turn, valid, limit=.16):
    state = Switchback(limit)
    estimate = np.array([state.update(*row) for row in zip(z, turn, valid, strict=True)])
    return estimate, state.events


def anchor(z):
    """Bound drift only during a quiet launch-level approach. Stop on departure.

    Freeze the learned offset at the first sustained excursion. Never assume
    that the user returned or remained on the same level after going away.
    """
    estimate = z.copy()
    trail = []
    drift = 0.
    away = 0
    locked = False
    for i, reading in enumerate(z):
        if not np.isfinite(reading):
            trail.clear()
            locked = True
            continue
        trail = (trail + [reading])[-40:]
        away = away + 1 if abs(reading-drift) >= 1.4 else 0
        if away >= 4:
            locked = True
        if not locked and len(trail) == 40 and max(trail)-min(trail) < 1.2:
            drift += np.clip(.035*(sum(trail)/len(trail)-drift), -.0125, .0125)
        estimate[i] -= drift
    return estimate


def variants(z, turn, valid):
    fast, events = correct(z, turn, valid)
    slow, _ = correct(z, turn, valid, limit=.02)
    quiet = anchor(z)
    both, adjusted = correct(quiet, turn, valid, limit=.02)
    return dict(base=z, fast=fast, slow=slow, quiet=quiet, both=both), (events, adjusted)


def predict(channels, launch):
    """Absolute receipt seconds in, causal base and corrected relative metres out."""
    data = {}
    for key in ('ACCE', 'GYRO', 'PRES'):
        a = channels[key].copy()
        a[:, 0] = np.rint(a[:, 0] * 1000.) - round(launch * 1000.)
        data[key] = a
    t, z = height.predict(data['PRES'], 0.)
    if not len(t):
        return t, *variants(z, [], [])
    for a in data.values():
        a[:, 0] *= .001
    # The wall clock keeps ticking between sensor packets. This last tick
    # sets the length only. It does not create or backfill a sensor value.
    obs = motion.encode(dict(data, CLOCK=np.array([[t[-1]]])), 0.)
    k = min(len(t), len(obs['t']))
    if not np.array_equal(t[:k], obs['t'][:k]):
        raise ValueError('Time base mismatch')
    turn = np.zeros(len(t))
    ok = np.zeros(len(t), bool)
    turn[:k], ok[:k] = obs['turn'][:k], obs['valid'][:k]
    return t, *variants(z, turn, ok)
