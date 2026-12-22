"""Half-second, bounded-history replay of the primary history_rank policies.

Pass the already computed raw and combined displays. No survey, training
data, checkpoint times, destination or future stream are needed here.
"""
import numpy as np

from . import estimator as est

THRESHOLDS = {'research': .22, 'phone': .12, 'external': .12}
MAX_TICKS = 26  # The last 24 displacements, current point and parity alignment.


def _row(value, width):
    data = np.asanyarray(value)
    if data.shape != (width,) or data.dtype.kind not in 'iuf':
        raise ValueError('Expected a real-valued row')
    if data.dtype.kind != 'f':
        data = data.astype(float)
    return np.ma.filled(data, np.nan).copy()


def _proposals(pair):
    if pair is None:
        return np.zeros(8, complex), np.zeros(8, np.float32)
    z, score = pair
    z = np.asanyarray(z)
    if z.ndim != 1 or len(z) > 8 or z.dtype.kind not in 'iufc':
        raise ValueError('Expected up to eight complex positions')
    q = _row(score, len(z))
    z = np.ma.filled(z.astype(complex), np.nan)
    return np.pad(z, (0, 8-len(z))), np.pad(q, (0, 8-len(q)))


class Tracker:
    """One instance per walk, with tick zero the first grid observation."""

    def __init__(self, model, mode):
        if mode not in THRESHOLDS:
            raise ValueError('Unknown history_rank mode')
        self.model = model
        self.mode = mode
        self.reset()

    def reset(self):
        self.history = []
        self.grid = []
        self.tick = -1
        self.active = 0
        self.latest = None
        self.last = self.target = self.residual = self._offset = 0j
        self.gain = 0.

    def _rank(self):
        s, view, v = (np.asarray(x) for x in zip(*self.history, strict=True))
        z, score = (np.asarray(x) for x in zip(*self.grid, strict=True))
        k = len(v)-1
        if self.tick > k:
            # The first retained velocity only seeds the cumulative sum; no
            # difference uses an earlier position. Keep the global summation
            # order so very small residuals agree with the batch scorer.
            if not np.isfinite(v[0]):
                s[0] = np.nan
                v[0] = 0j
            v[0] += self._offset
        options, features, valid = est.evidence(
            s, view, v, z, score, self.mode != 'phone', [k])
        values = np.zeros(valid.shape[1])
        if valid.any():
            values[valid[0]] = self.model.predict(features[valid])
        best = int(values.argmax())
        return options[0, best], values[best]

    def update(self, s_row, view_row, v, proposals=None):
        """Return one new [east, north, floor] row. Advance through gaps too.

        On even ticks supply (complex positions, scores), up to eight pairs.
        None means unavailable, and zero or masked scores provide no vote.
        On odd ticks do not repeat the last observation.
        """
        i = self.tick+1
        if i % 2 and proposals is not None:
            raise ValueError('Grid readings are accepted only at even ticks')
        s, view = _row(s_row, 3), _row(view_row, 3)
        step = complex(v)
        if not i % 2:
            self.grid.append(_proposals(proposals))
        self.tick = i
        self.history.append((s, view, step))
        if len(self.history) > MAX_TICKS:
            # Evict in pairs so the local grid always begins on an even tick.
            for _, _, old in self.history[:2]:
                if np.isfinite(old):
                    self._offset += old
            del self.history[:2]
            del self.grid[0]

        target, gain = self._rank()
        base = complex(*view[:2])
        good, start = est.segments(*(np.asarray(x) for x in
                                    zip(*self.history[-2:], strict=True)))
        threshold = THRESHOLDS[self.mode]
        if not good[-1] or start[-1] == len(good)-1:
            self.residual = 0j
        elif (gain >= threshold and self.gain >= threshold and
              abs(self.target+step-target) <= 3.):
            request = est.cap(target-base, 32.)
            previous = self.last-complex(*self.history[-2][1][:2]) if self.latest == i-1 else 0j
            self.residual = previous+est.cap(request-previous, .85)
            self.active += 1
        else:
            self.residual *= .85
        self.target, self.gain = target, gain
        output = view.copy()
        if np.isfinite(base):
            value = base if self.latest is None else (
                self.last+est.cap(base+self.residual-self.last, 1.5*(i-self.latest)))
            output[:2] = value.real, value.imag
            self.last, self.latest = value, i
        return output
