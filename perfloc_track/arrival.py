"""Causal endpoint-direction classifier. No position, label or segment boundary input."""
import numpy as np
from floorflow.model import probabilities

LAGS = (8, 16, 24, 32, 48, 64, 96)
MISSING = -2


def features(obs):
    n = len(obs['turn'])
    # Start at the first tick in both sources. Never use an offline baseline.
    p = obs['p'][1:]
    if len(p) != n or (p[np.isfinite(p)] <= 0).any():
        raise ValueError('Invalid pressure channel')
    valid = np.isfinite(p)
    z = -8434.5*np.log(np.where(valid, p, 1000.) / 1000.)
    angle = np.where(obs['valid'], abs(obs['turn']), 0.)
    activity = np.where(obs['valid'], obs['X'][:, 7], 0.)
    i = np.arange(n)
    seen = np.maximum.accumulate(np.where(~valid, i, -1))
    data = []
    for lag in LAGS:
        back = np.maximum(i-lag, seen+1).clip(max=i)
        delta = z-z[back]
        # Exclusive prefix sum gives O(1) cumulative IMU features per tick.
        def total(v):
            prefix = np.r_[0., np.cumsum(v)]
            return prefix[1:]-prefix[back+1]
        values = np.lib.stride_tricks.sliding_window_view(
            np.pad(z, (lag, 0), mode='edge'), lag+1)
        keep = i[:, None]-np.arange(lag, -1, -1) >= back[:, None]
        lo = np.where(keep, values, np.inf).min(1)
        hi = np.where(keep, values, -np.inf).max(1)
        data.extend((delta, z-lo, hi-z, hi-lo, total(angle),
                     total(activity)/np.maximum(i-back, 1), (i-back)/lag))
    x = np.column_stack(data)
    if not np.isfinite(x).all():
        raise ValueError('Unexpected non-finite features')
    return x, valid


def predict(obs, weights):
    x, ok = features(obs)
    base = np.where(abs(x[:, 7]) >= 1., np.sign(x[:, 7]), 0).astype(int)
    learned = probabilities(x, weights).argmax(1)-1
    return {k: np.where(ok, v, MISSING) for k, v in [('base', base), ('learned', learned)]}


def index(t, q):
    ix = np.searchsorted(t, q, side='right')-1
    ok = ix >= 0
    ok[ok] &= q[ok] - t[ix[ok]] <= .501
    return ix, ok


def collect(t, result, q):
    ix, ok = index(t, q)
    out = np.full(len(q), MISSING, dtype=int)
    out[ok] = result[ix[ok]]
    return out
