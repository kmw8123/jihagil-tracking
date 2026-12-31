"""Field inference. Coordinates are complex east + north * 1j metres from start."""
import json
from pathlib import Path

import numpy as np

from . import context, kinematic, motion, rank, stride

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "axis_rank.npz"
POPULATION = json.loads((HERE / "population.json").read_text(encoding="utf-8"))
TICK = "local phase spin yaw mlp cnn ok context baro gyro t raw p delay stage7 forward margin stage6".split()
FIX = ["index", "z", "acc"]


def load_weights(path=WEIGHTS):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def candidates(a, beta, query=None):
    """84 trajectories. Only query during fitting; no reference clock in inference."""
    if set(a) != set(TICK + FIX):
        raise ValueError("Expected sensor features only")
    n = len(a["t"])
    if n < 2 or not np.allclose(a["t"], np.arange(n) * .5, atol=1e-6, rtol=0.):
        raise ValueError("Expected a zero-based 2 Hz clock")
    if any(len(a[k]) != n for k in TICK) or not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("Bad sensor shape or nonfinite values")
    ix = a["index"]
    if (ix.dtype.kind not in "iu" or np.any(ix <= 0) or np.any(ix >= n)
            or np.any(np.diff(ix) <= 0) or any(len(a[k]) != len(ix) for k in FIX)):
        raise ValueError("Invalid fix clock")
    z, names = kinematic.generate(a)
    extra = motion.tracks(a, beta)
    z = np.c_[z, np.stack(list(extra.values()), axis=1)]
    z, names = motion.expand(a, z, [*names, *extra])
    x, labels = context.features(a, z, names, query)
    return (z if query is None else z[query]), x, labels


def choose(z, pred):
    """Vectorized specialization of controller.cpp for the locked axis_rank settings."""
    b = pred[:, :1]
    hit = pred[..., 0] - b[..., 0] + .22 * (pred[..., 1] - b[..., 1]).astype(float)
    p = pred.astype(float)
    net = p[..., 4] - 1.75 * p[..., 5]
    physical = p[..., 2] - 1.75 * p[..., 3] + .62 * p[..., 6]
    value = .92 * hit + .58 * net + .05 * physical - .024
    value -= .075 * np.minimum(1., .03 * abs(z - z[:, :1]))
    value[:, 0] = 0.
    target = z[np.arange(len(z)), value.argmax(axis=1)]
    return kinematic.display(target)


def axis_rank(a, params):
    z, x, _ = candidates(a, params["beta"])
    return choose(z, rank.infer(x, params))


def population(p, base, peaks, settings=POPULATION):
    """Apply only the population arm. There is no per-user tuning or GPS residual."""
    if p.ndim != 1 or base.shape != p.shape or peaks.shape != (len(p), 3) or not len(p):
        raise ValueError("Expected 2 Hz horizontal inertial and base positions and three peak features")
    if not all(np.isfinite(i).all() for i in (p, base, peaks)):
        raise ValueError("Nonfinite model inputs")
    d, _, u = stride.stride(p, peaks, settings["beta"])
    length = abs(stride.diff(p))
    change = u * np.where((peaks[:, 2] > .65) & (length > .14), d - length, 0.)
    alpha = 1. - np.exp(-.5 / settings["seconds"])
    correction = settings["gain"] * stride.distance_limit(stride.avg(change, alpha) / alpha, 9.)
    return kinematic.display(base + stride.distance_limit(correction, 10.))


def peaks(accel, start_s, n):
    """Causal accelerometer samples, seconds and m/s², gravity retained."""
    accel = np.asarray(accel, dtype=float)
    if (accel.ndim != 2 or accel.shape[1] != 4 or not np.isfinite(accel).all()
            or not np.isfinite(start_s) or np.any(np.diff(accel[:, 0]) < 0)):
        raise ValueError("Expected ordered [time_s, ax, ay, az]")
    return stride.peak_channels(accel, start_s, n)


def predict(a, accel, start_s, params=None, settings=POPULATION):
    base = axis_rank(a, load_weights() if params is None else params)
    return population(a["p"], base, peaks(accel, start_s, len(base)), settings)
