"""Causal, direction-independent phone magnetic observations, in microtesla.

No floor, reference position, reception identifier or route is an input.
Absolute vertical field is weakly identifiable for a nearly level handset.
Use the local deviations as well as the absolute measurements across phones.
"""
import re

import numpy as np
from scipy.spatial.transform import Rotation

from tracking.motion import at
from uah_trial.odometry import _read, _sample


NAMES = ('vertical', 'horizontal', 'total', 'vertical_delta', 'horizontal_delta', 'change')


def _orientation(sensor, t, grid):
    acc = _read(sensor, b'ACCE', (0, 2, 3, 4))
    gravity, have = _sample(acc, t, .16)
    norm = np.linalg.norm(gravity, axis=1)
    have &= (norm > 5.) & (norm < 16.)
    up = gravity / norm.clip(.01)[:, None]
    # Only the vertical axis of the Android rotation vector is needed.
    # Reject inconsistent quaternions and ignore magnetic compass yaw.
    ah = _read(sensor, b'AHRS', (0, 5, 6, 7))
    q, live = at(ah, grid, .16)
    x, y, z = q.transpose(2, 0, 1)
    sq = x*x+y*y+z*z
    w = np.sqrt((1.-sq).clip(0.))
    rv = np.stack((2.*(x*z-w*y), 2.*(y*z+w*x), 1.-2.*(x*x+y*y)), 2).mean(1)
    agree = (live & (sq <= 1.003)).all(1) & (np.linalg.norm(rv-up, axis=1) < .24)
    up[agree] = rv[agree] / np.linalg.norm(rv[agree], axis=1)[:, None]
    return up, have


def _turns(sensor, t):
    # Each median field is centered 120 ms before its output tick. Integrate
    # between those centers using only sensor intervals already received.
    g = _read(sensor, b'GYRO', (0, 1, 2, 3, 4))
    idx = (t-.12).searchsorted(g[:, 0])
    live = (idx < len(t)) & (g[:, 0] > t[0]-.62)
    dt = np.diff(g[:, 1], prepend=g[:1, 1]).clip(0., .025)

    def total(rate):
        return np.bincount(idx[live], weights=(dt*rate)[live], minlength=len(t))

    angle = np.column_stack([total(axis) for axis in g[:, 2:].T])
    span = total(1.)
    return Rotation.from_rotvec(angle).as_matrix(), (span > .3) & (span < .7)


def _correct(m, rotation, valid):
    # R maps this measurement back into the previous phone frame. For a
    # locally constant ambient field and a phone-fixed offset b,
    # (R - I)b = R*m_now - m_previous. Small rotations carry little weight.
    identity = np.eye(3)
    matrix = rotation - identity
    difference = (rotation @ m[..., None])[..., 0] - np.roll(m, 1, axis=0)
    gram = np.zeros((3, 3))
    rhs = np.zeros(3)
    bias = np.zeros(3)
    result = np.empty_like(m)
    for i in range(len(m)):
        if i and valid[i]:
            a, y = matrix[i], difference[i]
            # Suppress local magnetic anomalies. Ridge regularization keeps
            # the correction near zero on unobserved rotation axes.
            residual = np.linalg.norm(y-a@bias)
            weight = min(1., 5./max(.01, residual))
            gram = .999*gram + weight*(a.T@a)
            rhs = .999*rhs + weight*(a.T@y)
            bias = np.linalg.solve(gram+.25*identity, rhs)
            bias *= min(1., 120./max(.01, np.linalg.norm(bias)))
        result[i] = m[i]-bias
    return result


def _recent(x, valid, width):
    # A receipt gap breaks rather than bridges the local context.
    end = np.arange(len(x))+1
    start = np.maximum(end-width, np.maximum.accumulate(np.where(valid, 0, end)))
    prefix = np.cumsum(np.r_[0., np.where(valid, x, 0.)])
    return (prefix[end]-prefix[start])/(end-start).clip(1)


def channels(sensor: bytes, t: np.ndarray) -> np.ndarray:
    """Return N x 6 microtesla values. Any unavailable tick is entirely NaN.

    Vertical is signed along device-estimated up. The two deltas subtract
    trailing 10-second means. Change is the smoothed magnitude of a one-second
    field difference after gyro compensation. If rotations are unavailable
    use change in the vertical/horizontal components only.
    """
    if not isinstance(sensor, bytes) or re.search(rb'^POSI;', sensor, re.M):
        raise ValueError('Expected sensor-only bytes')
    t = np.asarray(t, dtype=float)
    if (t.ndim != 1 or not np.isfinite(t).all()
            or not np.allclose(np.diff(t), .5, rtol=0., atol=1.e-7)):
        raise ValueError('Expected a half-second clock')
    out = np.full((len(t), len(NAMES)), np.nan)
    if not len(t):
        return out
    grid = t[:, None] - np.arange(13)*.02
    field = _read(sensor, b'MAGN', (0, 2, 3, 4))
    samples, seen = at(field, grid, .18)
    m = np.median(samples, axis=1)
    norm = np.linalg.norm(m, axis=1)
    usable = (seen.sum(1) >= 9) & (norm > 3.) & (norm < 300.)
    if not usable.any():
        return out
    up, gravity = _orientation(sensor, t, grid)
    usable &= gravity
    rotation, turned = _turns(sensor, t)
    step = turned & usable & np.r_[False, usable[:-1]]
    corrected = _correct(m, rotation, step)
    vertical = (corrected*up).sum(1)
    horizontal = np.linalg.norm(np.cross(corrected, up), axis=1)
    total = np.hypot(vertical, horizontal)
    change = np.zeros(len(t))
    if len(t) > 2:
        both = step[1:-1] & step[2:]
        ok = usable[:-2] & usable[1:-1] & usable[2:]
        # Apply today's fitted bias to both endpoints to avoid interpreting a
        # bias update as an environmental signal.
        prev = m[:-2] - m[2:] + corrected[2:]
        prior = (rotation[1:-1] @ rotation[2:] @ corrected[2:, :, None])[..., 0]
        fallback = np.hypot(vertical[2:]-vertical[:-2], horizontal[2:]-horizontal[:-2])
        change[2:] = np.where(ok, np.where(both, np.linalg.norm(prior-prev, axis=1),
                                           fallback), 0.)
    out[:] = np.column_stack((vertical, horizontal, total,
                              vertical-_recent(vertical, usable, 20),
                              horizontal-_recent(horizontal, usable, 20),
                              _recent(change, usable, 3)))
    out[~usable] = np.nan
    return out
