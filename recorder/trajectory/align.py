"""Offline supervision only. No map positions or poses enter sensor tensors."""
import math

import numpy as np

from .io import S

MAX_GAP = 0.25 * S
MAX_POSE_LAG = 0.4 * S


def local_motion(t, xyz, ids):
    """Short range, offline noise reduction. Keep segment ends and sharp bends.

    Chords on both sides are weighted by their actual timestamps. No filter
    across tracking gaps. Not a fix for long-term drift or phone/body offset.
    """
    if len(t) < 3:
        return xyz.copy(), 0.
    total = np.zeros_like(xyz)
    weight = np.ones(len(t))
    for stride in range(1, min(7, (len(t) + 1) // 2)):
        j = np.arange(stride, len(t)-stride)
        l, r = j-stride, j+stride
        valid = ((ids[l] == ids[j]) & (ids[j] == ids[r]) & (ids[j] >= 0)
                 & (t[j] - t[l] <= .12*S) & (t[r] - t[j] <= .12*S))
        j, l, r = j[valid], l[valid], r[valid]
        f = (t[j]-t[l])/(t[r]-t[l])
        shift = xyz[l] + f[:, None]*(xyz[r]-xyz[l]) - xyz[j]
        dist = np.linalg.norm(shift, axis=1)
        w = np.maximum(0., 1-(dist/.09)**2)**2
        total[j] += w[:, None]*shift
        weight[j] += w
    offsets = total / weight[:, None]
    return xyz + offsets, float(np.linalg.norm(offsets, axis=1).max(initial=0))


def segment_poses(poses, exclusions):
    """Reject bad states, cut jumps, never interpolate across cuts."""
    t = poses[:, 0].astype(np.int64)
    xyz = poses[:, [3, 5, 4]].copy()  # AR right, forward, up
    xyz[:, 1] *= -1
    q = poses[:, 6:10]
    norm = np.linalg.norm(q, axis=1)
    keep = ((poses[:, 2] == 1) & (poses[:, 1] - t <= MAX_POSE_LAG)
            & (np.abs(norm - 1) <= .05) & (np.abs(xyz) < 1e5).all(axis=1))
    q = q / np.where(keep, norm, 1.)[:, None]
    dt = np.diff(t)
    gap = dt > MAX_GAP
    leap = np.linalg.norm(np.diff(xyz, axis=0), axis=1) > .06 + 8 * dt / S
    turn = np.abs((q[1:] * q[:-1]).sum(axis=1)) < math.cos(math.pi / 8)
    cut = gap | leap | turn
    for a, b in exclusions:
        keep &= (t < a) | (t > b)
        cut |= (t[:-1] < a) & (t[1:] > b)
    ids = np.full(len(t), -1, dtype=np.int32)
    if len(t):
        new = keep & np.r_[True, (~keep[:-1]) | cut]
        ids[keep] = np.cumsum(new)[keep] - 1
    xyz[~keep] = np.nan
    return t, xyz, ids, int((cut & keep[:-1] & keep[1:]).sum())


def interpolate(t, xyz, ids, at):
    at = np.asarray(at, np.int64)
    out = np.full((len(at), 3), np.nan)
    sid = np.full(len(at), -1, dtype=np.int32)
    if len(t):
        j = np.minimum(np.searchsorted(t, at), len(t) - 1)
        i = np.where(t[j] == at, j, np.maximum(j - 1, 0))
        ok = (t[i] <= at) & (at <= t[j]) & (ids[i] == ids[j]) & (ids[i] >= 0)
        frac = (at - t[i]) / np.maximum(t[j] - t[i], 1)
        out[ok] = (xyz[i] + (xyz[j] - xyz[i]) * frac[:, None])[ok]
        sid[ok] = ids[j[ok]]
    return out, sid


def _rigid(p, y, weights):
    w = weights / weights.sum()
    cp, cy = w @ p, w @ y
    x, z = (p - cp)[:, :2].T
    u, v = (y - cy)[:, :2].T
    angle = np.arctan2(w @ (x*v - z*u), w @ (x*u + z*v))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return rot, cy - cp @ rot


def _fit(p, y, times, sigma):
    """Deterministic pair consensus followed by weighted rigid fit, no scale."""
    n = len(p)
    if n < 2:
        return None
    # Spread candidate pairs over time. Score each against all anchors.
    samples = np.unique(np.linspace(0, n-1, min(n, 20)).astype(int))
    w = np.maximum(sigma, .15) ** -2
    tol = np.maximum(1., 3*sigma)
    best = (-1, -np.inf)
    for k, a in enumerate(samples):
        for b in samples[k+1:]:
            dist = np.linalg.norm(p[a, :2] - p[b, :2])
            actual = np.linalg.norm(y[a, :2] - y[b, :2])
            if min(actual, dist) < 3 or abs(actual - dist) > max(1., .1 * dist):
                continue
            pair = [a, b]
            rot, off = _rigid(p[pair], y[pair], w[pair])
            error = np.linalg.norm(p @ rot + off - y, axis=1)
            ok = error <= tol
            score = (int(ok.sum()), -float(np.minimum(error / tol, 1).sum()))
            if score > best:
                inlier, best = ok, score
    if best[0] < max(2, math.floor(n / 2) + 1):
        return None
    # Three observations with one inconsistent point cannot identify the bad one.
    if n == 3 and best[0] < 3:
        return None
    rot, off = _rigid(p[inlier], y[inlier], w[inlier])
    residual = y - (p @ rot + off)
    rate = np.linalg.norm(np.diff(residual[inlier], axis=0), axis=1)
    if (rate > .25 + .12 * np.diff(times[inlier])/S).any():
        return None
    return rot, off, residual[inlier], inlier


def align(t, xyz, ids, controls):
    """Correct registered segments between bracketing anchors. Checks stay blind."""
    corrected = np.full_like(xyz, np.nan)
    ref = [c for c in controls if c["role"] == "anchor"]
    nfit = 0
    if ref:
        tm = np.array([c["t_ns"] for c in ref], np.int64)
        pts, seg = interpolate(t, xyz, ids, tm)
        y = np.array([c["point"] for c in ref])
        sigma = np.array([c["sigma_m"] for c in ref])
        for sid in np.unique(seg[seg >= 0]):
            ix = (seg == sid) & (sigma <= .75)
            fit = _fit(pts[ix], y[ix], tm[ix], sigma[ix])
            if fit is None:
                continue
            rot, off, residual, inlier = fit
            at = tm[ix][inlier]
            nfit += len(at)
            selected = (ids == sid) & (t >= at[0]) & (t <= at[-1])
            # Interpolate small residual drift by traveled distance. A stationary
            # phone does not get translated continually by elapsed time.
            p = xyz[selected]
            if len(p) < 2:
                continue
            dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            knot = np.interp(at, t[selected], dist)
            if (np.diff(knot) < .2).any():
                corrected[selected] = p @ rot + off
            else:
                delta = np.stack([np.interp(dist, knot, v) for v in residual.T], axis=1)
                corrected[selected] = p @ rot + off + delta
    checks = [c for c in controls if c["role"] == "check"]
    estimates = interpolate(t, corrected, ids, [c["t_ns"] for c in checks])[0]
    rows = []
    for c, estimate in zip(checks, estimates):
        err = estimate - c["point"]
        rows.append([c["t_ns"], *c["point"], c["sigma_m"], *estimate,
                     np.linalg.norm(err[:2]), abs(err[2])])
    return corrected, rows, nfit, len(ref)
