"""Causal sensor windows and a separate, offline, weak label pass."""
import numpy as np

from .align import interpolate
from .io import S


def _held(samples, grid, max_age, *, max_receipt_age=None, timing=False):
    """Hold the newest received sample. Age limits and timing outputs use seconds."""
    if not len(samples):
        x = np.zeros((len(grid), samples.shape[1]-2), np.float32)
        valid = np.zeros(len(grid), dtype=bool)
        if timing:
            return x, valid, np.zeros(len(grid), np.float32), np.zeros(len(grid), np.float32)
        return x, valid
    # If callbacks arrived out of order, choose most recent measurement
    # already received, not the last callback's possibly older reading.
    earliest = np.minimum.accumulate(samples[::-1, 1])[::-1]
    ix = np.searchsorted(earliest, grid, side="right") - 1
    age = grid - samples[ix, 0]
    valid = (ix >= 0) & (age >= 0) & (age <= max_age * S)
    if max_receipt_age is not None:
        valid &= (grid - samples[ix, 1]) <= max_receipt_age * S
    x = samples[ix, 2:].astype(np.float32)
    x[~valid] = 0.
    if timing:
        delay = samples[ix, 1] - samples[ix, 0]
        return (x, valid, np.where(valid, age / S, 0.).astype(np.float32),
                np.where(valid, delay / S, 0.).astype(np.float32))
    return x, valid


def inputs(data, duration, platform="android"):
    if platform not in ("android", "ios"):
        raise ValueError("Invalid platform")
    # No camera state or labels affect the number or timestamps of windows.
    seconds = int(duration // S)
    grid = np.arange(1, seconds * 50 + 1, dtype=np.int64) * (S // 50)
    start = np.arange(max(0, seconds - 1), dtype=np.int64)
    indices = start[:, None] * 50 + np.arange(100)
    a, av = _held(data["acc"], grid, .1)
    g, gv = _held(data["gyro"], grid, .1)
    m, mv = _held(data["mag"], grid, .25)
    # iOS can deliver fresh callbacks with a lagged measurement clock.
    # Keep both times visible to the model, never backfill before receipt.
    ios = platform == "ios"
    p, pv, age, delay = _held(data["baro"], grid, 4. if ios else 1.,
                              max_receipt_age=1.5 if ios else None, timing=True)
    return dict(t0_ns=start*S, t1_ns=(start+2)*S,
                imu=np.column_stack([a, g])[indices],
                imu_valid=(av & gv)[indices], mag=m[indices], mag_valid=mv[indices],
                baro=p[indices, 0], baro_valid=pv[indices],
                baro_age_s=age[indices], baro_delay_s=delay[indices])


def _pressure_warning(samples, start, end, t, xyz, ids):
    """Compare barometer and AR over a longer context, never a floor label."""
    if not len(samples):
        return np.zeros(len(start), bool), np.full(len(start), np.nan)
    ta, tb = start - S, end + S
    heights = []
    for at in (ta, tb, start, end):
        # Median of nearby samples, only for offline screening.
        lo = np.searchsorted(samples[:, 0], at - S//2)
        hi = np.searchsorted(samples[:, 0], at + S//2)
        heights.append(np.array([np.median(samples[i:j, 2]) if j > i else np.nan
                                 for i, j in zip(lo, hi)]))
    z = -8434. * np.log(heights[1] / heights[0])
    a, i = interpolate(t, xyz, ids, ta)
    b, j = interpolate(t, xyz, ids, tb)
    support = (i == j) & (i >= 0) & np.isfinite(z)
    diff = np.abs(z - (b[:, 2] - a[:, 2]))
    local = -8434. * np.log(heights[3] / heights[2])
    return support & (diff > 1.5), np.where(support & (diff <= .75), local, np.nan)


def _camera_delta(t, poses, start, delta):
    """Gravity-aligned displacement in the *initial device* viewing frame.

    This supervised target does not assume the person walks in this direction.
    """
    out = np.full_like(delta, np.nan)
    if not len(t):
        return out
    j = np.minimum(np.searchsorted(t, start), len(t)-1)
    i = np.where(t[j] == start, j, np.maximum(j-1, 0))
    q0, q1 = poses[i, 6:10], poses[j, 6:10]
    q1 = np.where((q0*q1).sum(axis=1)[:, None] < 0, -q1, q1)
    a = (start-t[i]) / np.maximum(1, t[j]-t[i])
    q = q0 + a[:, None] * (q1-q0)
    x, y, z, w = (q / np.maximum(1e-9, np.linalg.norm(q, axis=1)[:, None])).T
    # Camera -Z projected into the AR horizontal (X, -Z) plane.
    fx, fy = -2*(x*z + w*y), 1 - 2*(x*x + y*y)
    norm = np.hypot(fx, fy)
    good = np.isfinite(delta).all(axis=1) & (norm >= .35)
    dx, dy, dz = delta[good].T
    out[good, 0] = (fy[good]*dx - fx[good]*dy) / norm[good]
    out[good, 1] = (fx[good]*dx + fy[good]*dy) / norm[good]
    out[good, 2] = dz
    return out


def pressure_screen(x, data, t, xyz, ids):
    start, end = x["t0_ns"], x["t1_ns"]
    disagreement, local = _pressure_warning(data["baro"], start, end, t, xyz, ids)
    # Do not carry surveyed alignment across possible cabin movement.
    conflict = np.pad(disagreement, 1)
    risk = conflict[:-2] | conflict[1:-1] | conflict[2:]
    edges = np.diff(np.pad(risk, 1).astype(int))
    ranges = list(zip(start[edges[:-1] == 1], end[edges[1:] == -1]))
    return ranges, risk, local


def labels(x, data, t, xyz, ids, corrected, approximate, complete, risk, baro_change):
    start, end = x["t0_ns"], x["t1_ns"]
    a, i = interpolate(t, xyz, ids, start)
    b, j = interpolate(t, xyz, ids, end)
    left = np.searchsorted(t, start)
    right = np.searchsorted(t, end, side="right")
    nframes = right - left
    coverage = x["imu_valid"].mean(axis=1)
    pose_ok = (i >= 0) & (i == j) & (nframes >= 16)
    valid = pose_ok & (coverage >= .98) & ~risk & complete
    quality = coverage * np.minimum(1., nframes / 40.) * (.5 if approximate else 1.)
    quality[~valid] = 0
    delta = b - a
    delta[~valid] = np.nan
    camera = _camera_delta(t, data["pose"], start, delta)
    cm = interpolate(t, corrected, ids, end)[0] - interpolate(t, corrected, ids, start)[0]
    cm[~valid] = np.nan
    def supported(d):
        rise = d[:, 2]
        return (valid & (np.abs(rise - baro_change) <= .65)
                & ((np.abs(rise) < .3) | (rise * baro_change > 0)))
    return dict(delta_m=delta.astype(np.float32), delta_map_m=cm.astype(np.float32),
                delta_camera_m=camera.astype(np.float32), camera_valid=np.isfinite(camera).all(axis=1),
                valid=valid, vertical_valid=supported(delta), map_vertical_valid=supported(cm),
                pressure_conflict=risk,
                quality=quality.astype(np.float32), pose_ok=pose_ok,
                map_valid=np.isfinite(cm).all(axis=1),
                segment_id=np.where(pose_ok, i, -1).astype(np.int32))
