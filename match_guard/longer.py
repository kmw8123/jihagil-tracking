"""Causal 15 m magnetic matching and spatial agreement with the 10 m bank."""
import numpy as np

from field16 import model, prepare, sequence, survey
from uah_trial import calibration
from . import relative as short


LENGTH = 15
COUNT = 16
HISTORY = 76


def _trail(field, relative, heading, quality, levels, *, atlas=None, reverse=False, last=False):
    """Sample from a local origin so short and long replays agree at boundaries."""
    field = np.asarray(field, float)
    relative, heading = np.asarray(relative, complex), np.asarray(heading, complex)
    quality, levels = np.asarray(quality, float), np.asarray(levels, float)
    n = len(field)
    if (not n or field.shape != (n, 6) or levels.shape != (n,)
            or any(x.shape != (n,) or not np.isfinite(x).all()
                   for x in (relative, heading, quality))):
        raise ValueError('Expected synchronized half-second arrays')
    if reverse:
        if atlas is None:
            raise ValueError('Reverse profiles are survey-only')
        # The step arriving at the next reversed tick is the negative of
        # the original outgoing step. Keep original survey indices below.
        relative = np.r_[0j, -relative[:0:-1]]
        field, levels = field[::-1], levels[::-1]
        atlas = tuple(v[::-1] for v in atlas)
    ticks = np.arange(n-1 if last else 0, n)
    # One extra bracketing sample distinguishes a long pause just outside
    # the window from one with recent, continuous support.
    back = ticks[:, None]-np.arange(HISTORY+2)
    indices = back.clip(0)
    steps = relative[indices[:, :-1]]
    zero = np.zeros(len(ticks))
    dist = np.column_stack((zero, np.cumsum(abs(steps), axis=1)))
    path = np.column_stack((zero, np.cumsum(steps, axis=1)))
    dist[back < 0] = np.inf
    lags = np.arange(LENGTH+1, dtype=float)
    # At tied distances use the earliest visit to each metre mark, except
    # for metre zero, which always denotes the current measurement.
    right = np.column_stack([(dist <= lag).sum(1)-1 for lag in lags])
    left = np.minimum(right+1, np.minimum(ticks, HISTORY+1)[:, None])
    left[:, 0] = right[:, 0] = 0
    row = np.arange(len(ticks))[:, None]
    dl, dr = dist[row, left], dist[row, right]
    weight = ((dl-lags)/(dl-dr).clip(sequence.EPS)).clip(0., 1.)
    a, b = indices[row, left], indices[row, right]
    mag = sequence.interpolate(field[:, :3], a, b, weight)
    line = (1.-weight)*path[row, left] + weight*path[row, right]
    ok = (dl[:, -1] >= LENGTH) & (left[:, -1] <= HISTORY)
    ok &= np.isfinite(mag).all(axis=(1, 2)) & np.isfinite(levels[ticks])
    change = np.r_[False, np.diff(levels) != 0.]
    if atlas is None:
        gap = np.r_[False, ~np.isfinite(field[:-1]).all(1)]
        start = np.maximum.accumulate(np.where(change | gap, np.arange(n), 0))
        same = back >= start[ticks, None]
        ok &= (same & (dist >= LENGTH)).any(1)
        history = indices[:, :18]
        phase = sequence.unit(heading[history])*sequence.unit(relative[history]).conj()
        raw = (phase*(.1+quality[history])*(back[:, :18] >= 0)).sum(1)
        rotation = sequence.unit(raw)
        q = (abs(raw)/10.).clip(0., 1.)
    else:
        z, _, support = atlas
        jumps = np.cumsum(change | (support <= 0.))
        first = a[:, -1]
        ok &= (support[ticks] > 0.) & (support[first] > 0.) & (jumps[ticks] == jumps[first])
        actual = z[ticks, None]-sequence.interpolate(z, a, b, weight)
        cross = (actual*line.conj()).sum(1)
        rotation = sequence.unit(np.where(np.isfinite(cross), cross, 0j))
        ok &= abs(rotation) > .5
        q = support[ticks]
    line *= rotation[:, None]
    ok &= np.isfinite(line).all(1) & (abs(line[:, -1]) > 1.)
    original = n-1-ticks if reverse else ticks
    return sequence.Trail(original[ok], mag[ok].astype('f4'), line[ok].astype('c8'),
                          q[ok].astype('f4'))


def build(omit, origin):
    """Index both directions of authorized survey recordings, omitting paired phones."""
    meta = prepare.dev.ready()
    banks = []
    for pair in prepare.sv.split(omit)[0]:
        cached = prepare.load(pair)
        raw = calibration.load(pair)
        turn = cached['turn']
        relative = abs(raw['v'])*np.exp(1j*(turn.cumsum()-.5*turn))
        labels = prepare.dev.load(pair, meta)['reference']
        atlas = survey.align(cached['t'], labels, origin, relative)
        z, levels, _ = atlas
        for reverse in (False, True):
            trail = _trail(cached['field'], relative, raw['v'], raw['quality'], levels,
                           atlas=atlas, reverse=reverse)
            trail = trail.select((abs(relative[trail.tick]) > .12) | (trail.tick % 6 == 0))
            banks.append(model.Reference(trail, z[trail.tick], levels[trail.tick]))
    return model.union(banks)


def _key(trail):
    m, _ = short.centre(trail)
    h = trail.line[:, 2::2].astype(complex)
    return np.column_stack((m.reshape(len(h), 2*(LENGTH+1)), .18*h.real, .18*h.imag))


class Live:
    """Static survey index, no mutable tracking state. Pass a trailing window."""
    def __init__(self, bank):
        self.index = {}
        for level in np.unique(bank.floor):
            ref = bank.level(level)
            self.index[level] = (ref, _key(ref.trail))

    def _match(self, trail, levels, last):
        n = 1 if last else len(levels)
        z, p = np.zeros((n, COUNT), complex), np.zeros((n, COUNT))
        for level, (bank, keys) in self.index.items():
            x = trail.select(levels[trail.tick] == level)
            if not len(x.tick):
                continue
            for rows, idx, distance in short.pairs(x, bank.trail, (_key(x), keys), COUNT):
                tick = 0 if last else x.tick[rows]
                z[tick, :idx.shape[1]] = bank.z[idx]
                p[tick, :idx.shape[1]] = .30*np.exp(-distance*10./(4.*LENGTH))
        return z, p

    def __call__(self, field, relative, heading, quality, levels):
        levels = np.asarray(levels)
        if len(levels) > 81:
            raise ValueError('Pass at most 80 past ticks plus the current tick')
        return self._match(_trail(field, relative, heading, quality, levels, last=True),
                           levels, True)


def lookup(bank, field, relative, heading, quality, levels):
    """Return the 16 best same-floor matches per tick, zero padded."""
    levels = np.asarray(levels)
    trail = _trail(field, relative, heading, quality, levels)
    return Live(bank)._match(trail, levels, False)


def combine(z, p, y, q):
    """Vote with the top 16 candidates from each window. No future observations."""
    z, p = np.asarray(z), np.asarray(p)
    y, q = np.asarray(y), np.asarray(q)
    if (z.ndim != 2 or z.shape != (len(z), 32) or p.shape != z.shape
            or y.shape != (len(z), COUNT) or q.shape != y.shape
            or not all(np.isfinite(a).all() for a in (z, p, y, q))
            or np.any(p < 0.) or np.any(q < 0.)):
        raise ValueError('Expected aligned short and long match arrays')
    z, p = z[:, :COUNT], p[:, :COUNT]
    agree = np.exp(-.5*(abs(z[:, :, None]-y[:, None, :])/4.)**2)
    # Compute reciprocal support before applying any score updates.
    a = np.sqrt((agree*q[:, None, :]**2).sum(2)/(q*q).sum(1)[:, None].clip(.01))
    b = np.sqrt((agree*p[:, :, None]**2).sum(1)/(p*p).sum(1)[:, None].clip(.01))
    score = np.column_stack((1.2*p*(.3+.7*a), .8*q*(.3+.7*b)))
    order = np.argsort(-score, axis=1, kind='stable')
    return (np.take_along_axis(np.column_stack((z, y)), order, axis=1),
            np.take_along_axis(score, order, axis=1))
