"""Conservative causal Wi-Fi report-age proxy and bounded motion transport."""
import numpy as np


def batches(w, m):
    """Only two columns per source, receipt seconds and reported device seconds."""
    if w.ndim != 2 or w.shape[1] != 2 or m.ndim != 2 or m.shape[1] != 2:
        raise ValueError('Two times per row')
    if (np.diff(w[:, 0]) < 0).any() or (np.diff(m[:, 0]) < 0).any():
        raise ValueError('Non-monotone callback order')
    t, starts, n = np.unique(w[:, 0], return_index=True, return_counts=True)
    lag = np.full(len(t), np.nan)
    status = np.full(len(t), 'clock', dtype='<U10')
    if not len(m) or not len(t):
        return t, lag, status
    m = np.vstack(([-np.inf, 0.], m))
    i = m[:, 0].searchsorted(t, side='right')-1
    j = m[:, 0].searchsorted(t-.5, side='right')-1
    recent = (j > 0) & (t-m[i, 0] <= .2) & (t-.5-m[j, 0] <= .2)
    device = m[i, 1]-m[j, 1]
    stable = (m[j, 1] > 0.) & (device > 0.)
    stable[recent] &= abs(device[recent]-(m[i[recent], 0]-m[j[recent], 0])) <= .05
    for k in np.flatnonzero(recent & stable):
        scan = w[starts[k]:starts[k]+n[k], 1]
        age = m[i[k], 1]-scan
        # No extrapolation to a phone clock with an ambiguous epoch or a future scan.
        if not np.isfinite(scan).all() or (scan <= 0).any() or (age < 0.).any():
            status[k] = 'invalid'
            continue
        fresh = age[age <= 10.]
        if len(fresh) < 2:
            status[k] = 'few'
            continue
        lag[k] = np.average(fresh, weights=np.exp(-fresh/5.))
        status[k] = 'delay' if lag[k] >= .5 else 'short'
    return t, lag, status


def adjustment(t, v, floor, start_floor, eligible, w, m, seen):
    """Return changes to the current target, never to a prior tick."""
    if (not len(t) or not np.allclose(np.diff(t), .5, rtol=0., atol=1.e-5)
            or any(x.shape != t.shape for x in (v, floor, eligible))):
        raise ValueError('Expected aligned half-second ticks')
    batch, lag, status = batches(w, m)
    if not len(batch):
        return np.zeros(len(t), complex), np.full(len(t), np.nan), lag, status
    ix = batch.searchsorted(t, side='right')
    end = np.r_[-np.inf, batch][ix]
    held = (ix > 0) & (t-end < 3.)
    current = np.where(held, np.r_[np.nan, lag][ix], np.nan)
    apply = eligible & (current >= .5) & np.r_[False, np.isin(batch, seen)][ix]
    # Interpolate the IMU integral only. Both surrounding ticks are available at update time.
    begin = np.where(apply, end-np.nan_to_num(current), t)
    clock = np.r_[t[0]-.5, t]
    level = np.r_[start_floor, floor]
    flip = np.cumsum(np.r_[0, level[1:] != level[:-1]])
    edge = (clock.searchsorted(begin, side='right')-1).clip(0)
    apply &= (begin >= clock[0]) & (flip[edge] == flip[1:]) & np.isfinite(floor)
    total = np.r_[0j, np.cumsum(v)]
    dist = np.interp(end[apply], clock, total) - np.interp(begin[apply], clock, total)
    change = np.zeros(len(t), complex)
    change[apply] = dist*np.minimum(.5, 1.5/np.maximum(abs(dist), 1.e-9))
    return change, current, lag, status
