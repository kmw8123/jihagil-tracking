"""Causal diagnostic for four-Hz *received* phone samples. No map or labels."""
from collections import deque
from math import isfinite, log
from typing import NamedTuple

import numpy as np


class Bin(NamedTuple):
    acceleration: float
    dispersion: float
    rotation: float
    pressure: float


class Output(NamedTuple):
    pressure: int = 0
    pulse: int = 0
    departure: int = 0
    braking: int = 0


def summarize(data, start, end=None):
    """Right-closed, non-overlapping time bins. No late backfill or interpolation."""
    allowed = ('ACCE', 'GYRO', 'PRES')
    if end is None:
        end = max(a[-1, 0] for a in (data[k] for k in allowed) if len(a))
    size = int(np.floor((end-start)*4))
    stops = start + np.arange(size+1, dtype=float)/4
    med = {}
    for key in allowed:
        a = data[key]
        if np.any(np.diff(a[:, 0]) < 0):
            raise ValueError('Callbacks must preserve receipt time order')
        v = a[:, 1] if key == 'PRES' else np.linalg.norm(a[:, 1:], axis=1)
        i = np.searchsorted(a[:, 0], stops, side='right')
        v = v[i[0]:i[-1]]
        count = np.diff(i)
        block = np.repeat(np.arange(size), count)
        order = np.lexsort((v, block))
        good = np.where(count >= (1 if key == 'PRES' else 2))[0]
        pos = i[good] - i[0]
        lo = pos + (count[good]-1)//2
        hi = pos + count[good]//2
        result = np.full(size, np.nan)
        result[good] = .5*(v[order[lo]]+v[order[hi]])
        med[key] = result
        if key == 'ACCE':
            n = np.maximum(1, count)
            mean = np.bincount(block, weights=v, minlength=size)/n
            sq = np.bincount(block, weights=v*v, minlength=size)/n
            dispersion = np.sqrt(np.maximum(0, sq-mean*mean))
    return [Bin(*values) for values in zip(med['ACCE'], dispersion, med['GYRO'],
                                            med['PRES'], strict=True)]


def relative(old, current):
    return -8434.5*log(current/old) if old and current else 0.


def sign(value, threshold):
    return 1 if value >= threshold else -1 if value <= -threshold else 0


def evidence(row):
    if (not isfinite(row.acceleration) or not row.dispersion <= .30
            or not row.rotation <= .40):
        return 0
    return sign(row.acceleration-9.81, .28)


class Detector:
    """Pressure is required to display an initial direction. No floor assignment."""

    def __init__(self):
        self.n = 0
        self.last_p = None
        self.heights = deque(maxlen=13)
        self.previous_motion = self.previous_trend = 0
        self.pressure_run = self.motion_run = 0
        self.pending = self.riding = None

    def step(self, row):
        self.n += 1
        p = row.pressure if 250 <= row.pressure <= 1150 else None
        pair = [x for x in [self.last_p, p] if x]
        self.last_p = p
        current = sum(pair)/len(pair) if pair else None
        self.heights.append(current)
        delta = relative(self.heights[0], current) if len(self.heights) == 13 else 0.
        trend = sign(delta, .55)
        motion = evidence(row)
        self.pressure_run = self.pressure_run+1 if trend == self.previous_trend else 1
        self.motion_run = self.motion_run+1 if motion == self.previous_motion else 1
        self.previous_motion, self.previous_trend = motion, trend
        pressure = trend if self.pressure_run == 2 else 0
        pulse = motion if self.motion_run == 2 else 0
        departure = braking = 0
        if self.riding and self.n-self.riding[0] > 80:
            self.riding = None
        if self.pending and self.n-self.pending[0] > 16:
            self.pending = None
        if self.riding:
            began, d, base = self.riding
            if (pulse == -d and self.n-began >= 4
                    and d*relative(base, current) >= .55):
                braking = d
                self.riding = None
        elif pulse:
            self.pending = (self.n, pulse, self.heights[-3]) if len(self.heights) >= 3 else None
        if self.pending:
            began, d, base = self.pending
            if (trend == d and self.pressure_run >= 2
                    and d*relative(base, current) >= .55):
                departure = d
                self.riding, self.pending = self.pending, None
        return Output(pressure, pulse, departure, braking)


def replay(bins):
    detector = Detector()
    return [detector.step(row) for row in bins]


def inject(bins, direction):
    """Disjoint 8-second counterfactual blocks. Keep observed acceleration and gyro."""
    if direction not in (-1, 1):
        raise ValueError('Expected a direction')
    heights = [direction*1.2*np.clip(((i+1)*.25-2.)/4., 0., 1.) for i in range(32)]
    profile = 1000*np.exp(-np.asarray(heights)/8434.5)
    for i in range(0, len(bins)-31, 32):
        yield replay([b._replace(pressure=p) for b, p in zip(bins[i:i+32], profile, strict=True)])
