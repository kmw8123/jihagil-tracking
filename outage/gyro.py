"""Causal angular increments for a handheld phone, positive CCW in ENU.

Each sensor interval is credited when its second sample has arrived. We do
not move delayed callbacks into past output ticks. The calibration assumes
small net yaw in quiet periods; sustained very slow turns can violate it.
"""
import re

import numpy as np

from uah_trial.odometry import _read, _sample


def _bias(rate, span, variance, usable):
    """Estimate additive rad/s drift only over complete four-second windows."""
    size = 8

    def rolling(x):
        total = np.cumsum(np.r_[0., x])
        return total[size:] - total[:-size]

    valid = rolling(usable) == size
    centre = rolling(rate*span) / rolling(span).clip(.1)
    spread = (rolling(variance+rate**2)/size-centre**2).clip(0.)
    # Suppress vigorous motion and curves, especially genuine turns.
    weights = valid / (1.+(centre/.08)**4) / (1.+spread/.015)
    # Opposing turns can cancel in the mean without constituting a pause.
    weights[(abs(centre) > .12) | (spread > .16)] = 0.
    estimate = confidence = 0.
    result = np.zeros_like(rate)
    for i, (weight, value) in enumerate(zip(weights, centre), start=size-1):
        # Initial zero prior damps any single pause. Slow forgetting permits
        # thermal drift while retaining evidence through sparse intervals.
        confidence = confidence*(1.-1./900.) + weight
        estimate += (value-estimate)*weight/(8.+confidence)
        result[i] = estimate
    return result.clip(-.035, .035)


def increments(sensor: bytes, t: np.ndarray) -> np.ndarray:
    """Return radians for each interval (t-.5, t], using only ACCE and GYRO.

    Use up to ten seconds before launch for bias estimation. Missing gyro
    time contributes no rotation. No bias is learned without gravity.
    """
    if not isinstance(sensor, bytes) or re.search(rb'^POSI;', sensor, re.M):
        raise ValueError('Expected convert.query sensor bytes')
    t = np.asarray(t, dtype=float)
    if (t.ndim != 1 or not np.isfinite(t).all() or
            not np.allclose(np.diff(t), .5, atol=1.e-7, rtol=0.)):
        raise ValueError('Expected a finite half-second grid')
    if not len(t):
        return np.empty(0)
    warm = 20
    ticks = np.r_[t[0]-.5*np.arange(warm, 0, -1), t]
    g = _read(sensor, b'GYRO', (0, 1, 2, 3, 4))
    idx = ticks.searchsorted(g[:, 0])
    keep = (g[:, 0] > ticks[0]-.5) & (idx < len(ticks))
    if not keep.any():
        return np.zeros_like(t)
    idx = idx[keep]
    # Android sensor seconds may be boot-relative or Unix time. Only
    # differences matter. Treat duplicates and clock resets as zero duration,
    # and never extrapolate a sample through an extended dropout.
    dt = np.diff(g[:, 1], prepend=g[0, 1])[keep].clip(0., .025)
    omega = g[keep, 2:]

    def integrate(x):
        return np.bincount(idx, weights=x*dt, minlength=len(ticks))

    span = integrate(1.)
    rotation = np.column_stack([integrate(axis) for axis in omega.T])
    acc = _read(sensor, b'ACCE', (0, 2, 3, 4))
    gravity, live = _sample(acc, ticks, .16)
    norm = np.linalg.norm(gravity, axis=1)
    live &= (norm > 5.) & (norm < 16.)
    up = gravity / norm.clip(.01)[:, None]
    up[~live] = (0., 0., 1.)
    # Project angular velocity onto the derivative of the horizontal
    # screen-top azimuth. Near vertical, use rotation about gravity only.
    c = up[:, 1].copy()
    tilt = abs(c) < .85
    up[tilt, 1] = 0.
    up[tilt] /= (1.-c[tilt]**2)[:, None].clip(.25)
    yaw = (rotation*up).sum(1)
    rate = yaw / span.clip(.02)
    yaw_rate = (omega*up[idx]).sum(1)
    variance = (integrate(yaw_rate**2)/span.clip(.02)-rate**2).clip(0.)
    bias = _bias(rate, span, variance, live & (span > .30) & (span < .70))
    return (yaw-bias*span)[warm:]
