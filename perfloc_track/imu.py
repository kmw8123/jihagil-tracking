"""Causal recent ascent/descent fallback from frozen IPIN IMU rates.

One output per half-second, without pressure, start level, landmark times or
site identity. This estimates recent net direction, not a floor or a facility.
"""
import numpy as np
from floor_integral import model

MISSING = -2
TICKS = (16, 32, 48, 64)  # 8, 16, 24, 32 seconds


def _direction(rates, turn):
    """Decode one uninterrupted run. Rate columns are down, up in floors/tick."""
    end = np.arange(1, len(turn)+1)[:, None]
    begin = np.maximum(0, end-TICKS)

    def trailing(values):
        prefix = np.r_[0., np.cumsum(values, dtype=float)]
        return prefix[end]-prefix[begin]

    net = trailing(rates[:, 1]-rates[:, 0])
    yaw = trailing(turn)
    # Require a recent quarter floor. Give a strong reversal in the last
    # eight seconds priority over a longer, opposite excursion.
    short, recent = net[:, 0], net[:, 1]
    direction = np.sign(np.where(abs(short) >= .55, short, recent))
    signed = direction[:, None]*net
    fresh = (np.maximum(signed[:, 0], signed[:, 1]) >= .25) & (signed[:, 0] > -.25)
    # Same half-floor threshold as floor_integral.decode. A turn can support
    # a weaker excursion only inside the very same trailing window.
    supported = (signed >= .55) | ((signed >= .4) & (abs(yaw) >= 1.6))
    return np.where(fresh & supported.any(axis=1), direction, 0).astype(int)


def predict(obs):
    """Return -1 down, 0 no clear change, +1 up or -2 missing IMU."""
    t = np.asarray(obs['t'])
    valid = np.asarray(obs['valid'], dtype=bool)
    turn = np.asarray(obs['turn'])
    x = np.asarray(obs['X'])
    if (t.ndim != 1 or not np.isfinite(t).all() or
            not np.allclose(np.diff(t), .5, atol=1.e-6, rtol=0.) or
            valid.shape != t.shape or turn.shape != t.shape or
            x.ndim != 2 or len(x) != len(t) or x.shape[1] < 86):
        raise ValueError('Expected aligned half-second IMU observations')
    x = x[:, :86]  # The last two motion.encode columns are pressure-derived.
    valid = valid & np.isfinite(turn) & np.isfinite(x).all(axis=1)
    output = np.full(len(t), MISSING, dtype=int)
    # A sensor outage resets both the convolution and all running integrals.
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for a, b in boundaries.reshape(-1, 2):
        run = dict(X=x[a:b], turn=turn[a:b], valid=valid[a:b])
        output[a:b] = _direction(model.rates(run), run['turn'])
    return output
