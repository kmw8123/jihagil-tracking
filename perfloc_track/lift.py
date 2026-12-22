"""Pressure-independent paired acceleration detector. Returns causal reports, not stops."""
import numpy as np


def _validate(a):
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all() or (np.diff(a[:, 0]) < 0).any():
        raise ValueError('Expected ordered receipt seconds and three axes')


def _stats(channel, t):
    """Half-second right-closed bins, including a check for sparse arrivals."""
    edge = np.searchsorted(channel[:, 0], t, side='right')
    count = np.diff(edge)
    def mean(x):
        cs = np.r_[0., np.cumsum(x)]
        return np.diff(cs[edge])/np.maximum(count, 1)
    mag = np.linalg.norm(channel[:, 1:], axis=1)
    avg = mean(mag)
    return avg, np.maximum(0., mean(mag*mag)-avg*avg)**.5, count


def detect(acc, gyro):
    """Nx4 receipt seconds plus m/s² or rad/s to Nx2 report seconds, direction."""
    _validate(acc)
    _validate(gyro)
    if not len(acc):
        return np.empty((0, 2))
    grid = acc[0, 0] + .5*np.arange(1+int(np.floor((acc[-1, 0]-acc[0, 0])*2)))
    a, noise, count = _stats(acc, grid)
    w, _, gc = _stats(gyro, grid)
    # A pulse spans two bins. Quiet conditions at both ends reject steps.
    ok = (noise <= .7) & (count >= 3) & ((gc == 0) | (w < .7))
    ok &= (a >= 6.5) & (a <= 13.0)
    possible = ok[1:] & ok[:-1]
    events = []
    last = -1
    for j in np.flatnonzero(possible):
        # j starts braking. Wait for a further second of level acceleration.
        end = j+4
        if end > len(a) or j < last+5 or not ok[j+2:end].all():
            continue
        post = a[j+2:end].mean()
        if abs(a[j:j+2].mean()-post) < .25:
            continue
        candidates = []
        for i in range(max(last, 3, j-32), j-4):
            if not possible[i] or np.min(count[i-3:end]) < 3:
                continue
            # A handset may have a large accelerometer offset. Infer gravity
            # locally from the coast and adjacent steady samples.
            parts = np.r_[a[i-3:i], a[i+2:j], a[j+2:end]]
            g = np.median(parts)
            if abs(post-g) > .22 or abs(np.median(a[i-3:i])-g) > .25:
                continue
            start, stop = a[i:i+2]-g, a[j:j+2]-g
            sign = np.sign(start.mean())
            if min(np.min(sign*start), np.min(-sign*stop)) < .15:
                continue
            high, low = sorted((abs(start.mean()), abs(stop.mean())), reverse=True)
            if not .32 <= low <= high <= 1.65 or low < .5*high:
                continue
            if np.mean(noise[i:end]) > .65 or np.mean(abs(parts-g) > .35) > .25:
                continue
            candidates.append((low-.5*(high-low), sign))
        if candidates:
            _, sign = max(candidates)
            events.append((grid[end], sign))
            last = end
    return np.asarray(events, dtype=float).reshape(-1, 2)
