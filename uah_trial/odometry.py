"""Hand-held 2 Hz odometry. App receipt time gates every sensor observation.

Yaw is positive counterclockwise in the east + i*north frame. The top of the
phone is the forward axis. No mounting angle, route or device identifier is
supplied. The caller can calibrate a mounting angle on separate surveys.
"""
import re

import numpy as np

from tracking.motion import at


def _read(sensor, name, columns):
    records = re.finditer(b'^'+name+rb';([^\r\n]+)', sensor, re.M)
    rows = (m[1].rstrip(b';') for m in records)
    first = next(rows, None)
    if first is None:
        return np.empty((0, len(columns)))
    from itertools import chain
    d = np.loadtxt(chain((first,), rows), delimiter=';', usecols=columns,
                   ndmin=2, comments=None)
    d = d[np.isfinite(d).all(axis=1)]
    if np.any(np.diff(d[:, 0]) < 0):
        d = d[np.argsort(d[:, 0], kind='stable')]
    return d


def _mean(x, n):
    end = np.arange(1, len(x)+1)
    begin = (end-n).clip(0)
    total = np.cumsum(np.r_[0, x])
    return (total[end]-total[begin])/(end-begin)


def _sample(x, t, expiry):
    values, live = at(x, t[:, None]-np.arange(25)*.02, expiry)
    count = live.sum(1)
    return values.sum(1)/count.clip(1)[:, None], count >= 12


def _yaw(g, t, up):
    # Integrate actual sensor intervals within each received batch. Using
    # only the last value of a batch loses rapid turns on jittery receivers.
    receipt, device = g[:, 0], g[:, 1]
    k = t.searchsorted(receipt)
    use = (receipt > t[0]-.5) & (k < len(t))
    dt = np.diff(device, prepend=device[:1]).clip(0., .025)

    def total(value):
        return np.bincount(k[use], weights=value[use], minlength=len(t))

    rotation = np.column_stack([total(axis*dt) for axis in g[:, 2:].T])
    # Derivative of the projected screen-top azimuth. Near vertical the
    # projection is singular, so keep just the rate about gravity.
    p = (rotation*up).sum(1)
    c = up[:, 1]
    yaw = np.where(abs(c) < .85, (p-c*rotation[:, 1])/(1-c*c).clip(.25), p)
    # Repeated app callbacks are a causal indicator of undersampling by the
    # upstream speed encoder. Limit compensation to a small range.
    clump = np.diff(receipt, prepend=-np.inf) < .0005
    tied = total(clump)/total(np.ones(len(g))).clip(1.)
    scale = 1.+.18*np.clip((_mean(tied, 30)-.01)/.04, 0., 1.)
    return yaw, total(dt), scale


def _bias(m, gyro, ok):
    # During a turn, with a locally fixed ambient field, u*(m-b) is
    # approximately constant. Estimate the phone-fixed horizontal bias b.
    # Ignore weak rotations and reduce the weight of inconsistent turns.
    now = np.arange(len(m))
    old = (now-4).clip(0)
    diff = gyro-gyro[old]
    power = abs(diff)**2
    estimate = (m*gyro-m[old]*gyro[old])*diff.conj()/power.clip(.05)
    valid = (ok & ok[old] & (power > .36) & (abs(estimate) < 130.) &
             (abs(estimate-m) < 65.))
    updates = np.zeros(len(m), complex)
    state = 0j
    mass = 0.
    for i in np.flatnonzero(valid):
        distance = abs(estimate[i]-state)
        weight = power[i]*min(1., (20.+150./(mass+1.))/max(.1, distance))
        state += (estimate[i]-state)*weight/(mass+weight)
        mass = min(28., mass+weight)
        updates[i] = state
    last = np.maximum.accumulate(np.where(valid, now, 0))
    return updates[last]


def _bearing(sensor, t, up, gyro, ready):
    # Android rotation vector x,y,z. Preserve only the top-axis projection.
    q = _read(sensor, b'AHRS', (0, 5, 6, 7))
    rot, available = at(q, t-.25, .16)
    x, y, z = rot.T
    norm2 = (rot*rot).sum(1)
    w = np.sqrt((1.-norm2).clip(0.))
    top = 2*(x*y-w*z)+1j*(1.-2*(x*x+z*z))
    available &= (norm2 <= 1.003) & (abs(top) > .25)
    m, usable = _sample(_read(sensor, b'MAGN', (0, 2, 3, 4)), t, .25)
    strength = np.linalg.norm(m, axis=1)
    usable &= ready & (strength > 3.) & (strength < 180.)
    bias = _bias(m[:, 0]+1j*m[:, 1], gyro, usable)
    m[:, 0] -= bias.real
    m[:, 1] -= bias.imag
    east = np.cross(m, up)
    field = np.linalg.norm(east, axis=1)
    east /= field.clip(.01)[:, None]
    corrected = east[:, 1]+1j*np.cross(up, east)[:, 1]
    usable &= (field > 2.) & (abs(corrected) > .25)
    # Preserve the native attitude for a small inferred bias. Reduce its
    # influence when rotation reveals a large hard-iron component.
    blend = np.where(available, np.clip((abs(bias)-15.)/20., 0., 1.), 1.)
    blend *= usable
    bearing = blend*corrected+(1.-blend)*top*available
    # Average in the gyro frame to avoid smoothing over a turn.
    phase = _mean(bearing*gyro.conj(), 28)
    strength = np.linalg.norm(m, axis=1)
    trust = np.where(usable, np.clip((95.-strength)/35., .1, 1.), .5)
    quality = abs(phase)*_mean(trust, 12)*ready
    return gyro*phase, quality.clip(0., 1.)


def motion(sensor: bytes, t: np.ndarray, old: np.ndarray) -> dict:
    """Return relative yaw (rad/tick), ENU displacement (m/tick) and confidence.

    Supply only convert.query bytes. Retain the existing displacement when
    gravity or heading is unavailable. Heading confidence is not a probability.
    """
    if not isinstance(sensor, bytes) or re.search(rb'^POSI;', sensor, re.M):
        raise ValueError('Expected anonymous sensor records')
    t, old = np.asarray(t, float), np.asarray(old, complex)
    if (t.ndim != 1 or t.shape != old.shape or not np.isfinite(t).all()
            or not np.isfinite(old).all() or not np.allclose(np.diff(t), .5, rtol=0, atol=1e-7)):
        raise ValueError('Expected matching finite half-second series')
    if not len(t):
        return dict(turn=t.copy(), v=old.copy(), quality=t.copy())
    acc, good = _sample(_read(sensor, b'ACCE', (0, 2, 3, 4)), t, .16)
    g = np.linalg.norm(acc, axis=1)
    good &= (g > 5.) & (g < 16.)
    up = acc/g.clip(.01)[:, None]
    up[~good] = (0., 0., 1.)
    turn, span, scale = _yaw(_read(sensor, b'GYRO', (0, 1, 2, 3, 4)), t, up)
    ready = good & (span > .30) & (span < .70)
    gyro = np.exp(1j*(np.cumsum(turn)-.5*turn))
    hd, quality = _bearing(sensor, t, up, gyro, ready)
    use = ready & (abs(hd) > .10)
    v = old.copy()
    v[use] = (abs(old[use])*scale[use]).clip(max=1.5)*hd[use]/abs(hd[use])
    return dict(turn=turn, v=v, quality=np.where(use, quality, 0.))
