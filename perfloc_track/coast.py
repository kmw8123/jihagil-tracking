"""Alternative paired-impulse detector for records starting during acceleration."""
import numpy as np
from . import lift


def detect(acc, gyro):
    lift._validate(acc)
    lift._validate(gyro)
    if not len(acc):
        return np.empty((0, 2))
    t = acc[0, 0]+.5*np.arange(1+int(np.floor((acc[-1, 0]-acc[0, 0])*2)))
    a, noise, size = lift._stats(acc, t)
    w, _, gc = lift._stats(gyro, t)
    # No samples before departure or after braking are required. The two
    # acceleration lobes should be approximately symmetric about the coast.
    ok = (noise < .55) & (size >= 3) & ((gc == 0) | (w < .6)) & (a >= 6.5) & (a <= 13.)
    starts = np.flatnonzero(ok[1:] & ok[:-1])
    events = []
    last = 0
    for j in starts:
        ids = starts[np.searchsorted(starts, max(last, j-48)):np.searchsorted(starts, j-4)]
        if not len(ids):
            continue
        braking = a[j:j+2].mean()
        change = .5*(a[ids]+a[ids+1])-braking
        ids = ids[(abs(change) >= .65) & (abs(change) <= 3.)]
        best = None
        for i in ids:
            if min(size[i:j+2]) < 3 or np.mean(noise[i:j+2]) > .5:
                continue
            coast = a[i+2:j]
            mid = np.median(coast)
            onset = a[i:i+2].mean()
            sign = np.sign(onset-braking)
            if abs(mid-.5*(onset+braking)) > .16:
                continue
            small = min(min(sign*(a[i:i+2]-mid)), min(sign*(mid-a[j:j+2])))
            if small < .14 or np.mean(abs(coast-mid) > .32) > .25:
                continue
            candidate = (small - np.mean(abs(coast-mid)), sign)
            if best is None or best[0] < candidate[0]:
                best = candidate
        if best is not None:
            events.append((t[j+2], best[1]))
            last = j+2
    return np.asarray(events, dtype=float).reshape(-1, 2)
