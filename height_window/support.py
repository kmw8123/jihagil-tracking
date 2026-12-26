"""Temporal corroboration for a known two-second barometer delay, 500 ms ticks."""
import numpy as np
from .model import delayed, design, residuals, SCALE, require

LAG = 4


def supported(p, imu, models):
    learned = residuals(p, imu, models, LAG)['combined']
    x, valid = design(p, imu, LAG)
    old = delayed(p, LAG)
    diff = np.abs(np.diff(-SCALE * np.log(old), prepend=np.nan))
    total = np.convolve(diff, np.ones(8), mode='full')[:len(p)]
    ok = valid & (learned * x[:, 2] > 0.) & (learned * x[:, 4] > 0.) & (np.abs(x[:, 4]) > .5 * total)
    vote = np.where(ok, np.sign(learned), 0.)
    active = ok & (vote == np.r_[0., vote[:-1]])
    cap = 3. * np.maximum(np.abs(x[:, 2]) / 2., np.abs(x[:, 4]) / 4.)
    return learned, np.where(active, np.clip(learned, -cap, cap), 0.)


def confirm(base, candidate, delta, levels):
    lookup = {k: i for i, k in enumerate(levels)}
    require(np.all(np.diff(levels) > 0), 'Map order')
    last = None
    holding = None
    until = -1
    out = np.array(base, dtype=float)
    used = False
    previous = None
    for i, (a, b, step) in enumerate(zip(base, candidate, delta, strict=True)):
        if not np.isfinite(a) or not np.isfinite(b):
            out[i] = np.nan
            previous = holding = last = None
            used = False
            continue
        if a != previous:
            last = holding = None
            used = False
            previous = a
        if holding is not None and i < until:
            out[i] = holding
            continue
        if used:
            continue
        direction = lookup[b] - lookup[a]
        if abs(direction) != 1 or step * direction <= 0.:
            last = None
            continue
        if last == b:
            holding, until, used = b, i + LAG, True
            out[i] = b
        last = b
    return out
