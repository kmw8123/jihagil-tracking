"""Check clock coverage and the model I/O only. Never score pilot people."""
import numpy as np

from pace_sources.tolife import pilot
from pace_sources.wu import check
from .evaluate import bounds, health, totals
from .model import DT, features, predict


def bouts(ticks, active):
    # A proxy for motion transitions, not evidence of a shared sensor clock.
    k = np.flatnonzero(np.convolve(active.astype(int), np.ones(12), mode="valid") == 12)
    if not len(k):
        return None
    return np.array([ticks[k[0]] - DT, ticks[k[-1] + 11]])


def inspect(model):
    sensors, ends, first, last = [], [], [], []
    counts = dict(phoneIdleEnds=0, referenceIdleEnds=0, bothIdleEnds=0, jointEdges=0,
                  referenceNegative=0, accelGaps100ms=0)
    for record in pilot():
        a = record.acceleration
        t, v, ok = predict(model, a)
        check(np.array_equal(np.isfinite(v), ok) and (v[ok] >= 0).all(), 'Invalid speed output')
        sensors.append(health(a, ok))
        counts["accelGaps100ms"] += int((np.diff(a[:, 0]) >= .100 - 1e-10).sum())
        t, x, _ = features(a)
        rt, rv = record.reference.T
        counts["referenceNegative"] += int((rv < 0).sum())
        ends.append(a[-1, 0] - rt[-1])
        idle_phone = all(np.mean((x[m, 0] < .14) & ok[m]) >= .90 for m in (t <= 5, t > t[-1] - 5))
        idle_ref = all(np.mean(abs(rv[m]) < .20) >= .90 for m in (rt <= 5, rt > rt[-1] - 5))
        counts["phoneIdleEnds"] += int(idle_phone)
        counts["referenceIdleEnds"] += int(idle_ref)
        counts["bothIdleEnds"] += int(idle_phone and idle_ref)
        imu = bouts(t, (x[:, 0] >= .14) & ok)
        grid = np.arange(1, int(rt[-1] / DT)+1) * DT
        r = bouts(grid, rv[np.searchsorted(rt, grid, side="right") - 1] >= .30)
        if r is not None and imu is not None:
            counts["jointEdges"] += 1
            first.append(imu[0] - r[0])
            last.append(imu[-1] - r[-1])
    check(len(sensors) == 6, 'Pilot changed')
    return dict(checks=counts, sensors=totals(sensors), endDifferenceS=bounds(ends),
                firstActiveDifferenceS=bounds(first) if first else None,
                lastActiveDifferenceS=bounds(last) if last else None,
                modelAccuracyComputed=False, independentRecordsOpened=0)
