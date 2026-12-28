"""Online display alternatives. No map, station, physical label or destination inputs."""
from collections import deque
from math import isfinite

import numpy as np

from ..lift_imu_evidence.detector import Detector, evidence


ARMS = ('original', 'immediateStop', 'restoreAtBrake', 'bounded', 'fromPulse',
        'axis', 'magnitude', 'vertical', 'combined')


def bounded(z, cap):
    if cap < 0 or not isfinite(cap) or not isfinite(abs(z)):
        raise ValueError('Expected a finite displacement and budget')
    return z if abs(z) <= cap else z*(cap/abs(z))


class Release:
    """Apply a confirmed offset to the live point only, at most four ticks."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.debt = 0j
        self.remaining = 0

    def step(self, delta, moving, correction=None, clear=False):
        if clear:
            self.reset()
        if abs(delta) > .92500001 or not isfinite(abs(delta)) or (not moving and delta):
            raise ValueError('Unexpected speed')
        if correction is not None:
            self.debt = correction
            self.remaining = 4
        if self.remaining <= 0:
            return delta
        value = delta
        if moving and delta:
            value = bounded(delta + bounded(self.debt, .75), .925)
            self.debt -= value-delta
        self.remaining -= 1
        if self.remaining == 0 or abs(self.debt) <= 1e-9:
            self.reset()
        return value


def signs(frame, bins):
    axis = frame[5] if frame[4] else 0
    votes = [evidence(b) for b in bins]
    other = votes[0] if len(votes) == 2 and votes[0] == votes[1] else 0
    return axis, other, bool((axis or other) and axis*other >= 0)


class Restore:
    def __init__(self):
        self.detector = Detector()
        self.release = [Release() for _ in range(3)]
        self.frames = deque(maxlen=64)
        self.tick = 0
        self.begin = None
        self.earliest = None
        self.invalid = -1

    def step(self, frame, bins):
        tick, status, x, y = frame[:4]
        if tick != (self.tick+1)*.5 or len(bins) > 2:
            raise ValueError('Invalid half-second cadence')
        if status not in ('moving', 'stopped', 'missing'):
            raise ValueError('Unknown sensor state')
        raw = complex(x, y)
        axis, inertia, veto = signs(frame, bins)
        filtered = 0j if veto else raw
        self.frames.append((self.tick, raw, filtered))
        if status == 'missing':
            self.invalid = self.tick

        start = stop = False
        for b in bins:
            item = self.detector.step(b)
            if item.departure:
                signal = self.detector.riding[0]
                # Signal index is one-based, on the second consecutive 250ms bin.
                self.earliest = (signal-2)//2
                self.begin = self.tick
                start = True
            if item.braking:
                stop = True

        offsets = [None]*3
        if stop and self.begin is not None and self.begin > self.invalid:
            # The two time windows differ only by the pressure approval delay.
            offsets[0] = -sum((d for t, d, _ in self.frames if t >= self.begin), 0j)
            if self.earliest > self.invalid and self.frames[0][0] <= self.earliest:
                offsets[1] = -sum((d for t, d, _ in self.frames if t >= self.earliest), 0j)
                offsets[2] = -sum((z for t, _, z in self.frames if t >= self.earliest), 0j)
        if self.detector.riding is None:
            self.begin = self.earliest = None

        out = [policy.step(d, status == 'moving', correction, start or status == 'missing')
               for policy, d, correction in zip(self.release, (raw, raw, filtered), offsets, strict=True)]
        self.tick += 1
        return (out[0], out[1], 0j if axis else raw, 0j if inertia else raw, filtered, out[2])


def infer(rows, bins):
    if len(bins) < 2*len(rows)-4:
        raise ValueError('Truncated acquisition')
    estimator = Restore()
    return np.array([estimator.step(frame, bins[2*i:2*i+2]) for i, frame in enumerate(rows)],
                    dtype='<c16').reshape(-1, len(ARMS)-3)
