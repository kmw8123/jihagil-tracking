"""Diagnostics only. No measurement or timing statistic is sent to a tracker."""
import re
import numpy as np


def elapsed(times, query):
    """Time since last receipt. Do not substitute the first or final sample."""
    times = np.asarray(times, float)
    if np.any(np.diff(times) < 0):
        raise ValueError("Receipt times must be sorted")
    idx = np.searchsorted(times, query, side="right") - 1
    out = np.full(np.shape(query), np.inf)
    ok = idx >= 0
    out[ok] = np.asarray(query)[ok] - times[idx[ok]]
    return out


def brackets(blob, labels, ticks):
    """Check clock consistency in original file order, before any sorting."""
    pos = list(re.finditer(rb"(?m)^POSI;([^;\r\n]+);[^\r\n]+", blob))
    stamps = np.array([float(m[1]) for m in pos])
    if not np.array_equal(stamps, labels) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Raw/cache checkpoint times differ or are not increasing")
    imu = re.compile(rb"(?m)^(?:ACCE|GYRO);([^;\r\n]+);")
    sensor = re.compile(rb"(?m)^(?:ACCE|GYRO|PRES|GNSS|AHRS|MAGN|WIFI|BLE4);([^;\r\n]+);")
    results = []
    for m, now, tick in zip(pos[1:], stamps[1:], ticks, strict=True):
        lo, hi = max(0, m.start()-65536), m.end()+65536
        before = list(imu.finditer(blob, lo, m.start()))
        after = imu.search(blob, m.end(), hi)
        left = now-float(before[-1][1]) if before else np.inf
        right = float(after[1])-now if after else np.inf
        next_times = [float(q[1]) for q in sensor.finditer(blob, m.end(), hi)]
        first = min(next_times, default=np.inf)
        results.append((left, right, first < now, first == now, first <= tick))
    return np.array(results, dtype=float)


def success(t, path, q, truth, levels, distance=5.):
    """Regrade on a fixed clock. Never interpolate or use a future/expired fix."""
    if not len(t):
        return np.zeros(len(q), bool)
    k = np.searchsorted(t, q, side="right")-1
    j = np.maximum(0, k)
    ok = (k >= 0) & (q-t[j] <= .501) & np.isfinite(path[j]).all(1)
    return ok & (path[j, 2] == levels) & (np.linalg.norm(path[j, :2]-truth, axis=1) <= distance)


def counts(a, b):
    return dict(n=len(a), prior=int(a.sum()), greedy=int(b.sum()),
                gained=int((~a & b).sum()), lost=int((a & ~b).sum()))


def summary(v):
    good = v[np.isfinite(v)]
    out = dict(n=len(v), missing=len(v)-len(good))
    if len(good):
        out.update(zip(("p50", "p90", "p99", "max"),
                       np.percentile(good, (50, 90, 99, 100)).round(5).tolist()))
    return out
