"""Turn time-ordered packets into 20 factors at each display tick."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .fixes import diagnostics, motion_select, points, predict

HERE = Path(__file__).resolve().parent / "weights"


def changes(height, f, level):
    """At a stable landing compare with the departure, not any intermediate level."""
    n = len(f)
    out = np.full(n, -1, int)
    origin = f[0]
    last = 0
    bias = 0.0
    for j in range(1, n):
        if abs(height[j] - level[origin] - bias) < 0.75:
            bias += 0.15 * (height[j] - level[origin] - bias)
            last = j
        if f[j] == origin or j < 3:
            continue
        alt = f[j]
        if (
            abs(height[j] - level[alt] - bias) < 1.05
            and abs(height[j - 1] - level[alt] - bias) < 1.28
            and abs(height[j] - height[j - 2]) < 0.56
        ):
            out[j] = max(0, last - 2)
            origin = alt
            bias = height[j] - level[origin]
            last = j
    return out


def steps(raw):
    """Regularize pace using recent walking increments, retaining heading changes."""
    delta = np.diff(raw, prepend=raw[0])
    v = abs(delta)
    active = v > 0.08

    def smooth(x):
        return lfilter([0.067], [1.0, -0.933], x)

    speed = smooth(active * np.minimum(v, 1.35)) / np.maximum(smooth(active.astype(float)), 1.0e-5)
    blend = np.clip(0.87 - abs(speed - v) * 0.6, 0.3, 0.87)
    return np.where(active, delta * (1 - blend + blend * speed / np.maximum(0.001, v)), 0j)


def prepare(surface, t, raw, obs, pressure, start, net):
    if not len(raw) or not np.allclose(np.diff(t), 0.5):
        raise ValueError("2Hz samples required")
    f, h, _ = surface.floor(pressure, start)
    dep = changes(h, f, dict(surface.level))
    v = np.where(dep >= 0, raw - raw[np.maximum(0, dep)], 0j)
    clean = motion_select(t, raw, obs)
    prior = predict(t, raw, clean, net)
    delta = steps(raw)
    data = np.zeros((len(raw), 12))
    data[:, 0:2] = points(delta)
    data[:, 2:4] = points(prior)
    i = clean["index"]
    if len(i):
        data[i, 4:6] = points(clean["z"])
        data[i, 6] = clean["acc"]
        data[i, 7] = diagnostics(t, raw, clean, net)["trust"]
    data[:, 8] = dep
    data[:, 9] = f
    data[:, 10:12] = points(v)
    if not np.isfinite(data).all():
        raise ValueError("invalid motion input")
    return data, clean


def features(d):
    v = np.abs(d)
    moving = v > 0.08
    speed = np.clip(v, 0.07, 1.48)
    x = [speed, np.log(speed), moving.astype(float)]
    for time in (2.0, 8.0, 28.0):
        r = np.exp(-0.5 / time)

        def filt(a):
            return lfilter([1.0 - r], [1.0, -r], a)

        denom = np.maximum(filt(moving.astype(float)), 0.0001)

        def avg(a):
            return filt(a * moving) / denom

        mean = avg(speed)
        sd = np.sqrt(np.maximum(0.0, avg(speed**2) - mean**2))
        consistency = abs(avg(d / np.maximum(v, 0.04)))
        x.extend([mean, sd, speed - mean, np.log((speed + 0.08) / (mean + 0.08)), consistency, denom])
    return np.column_stack(x)


def design(x, m):
    u = np.clip((x - m["center"]) / m["scale"], -4.0, 4.0)
    return np.c_[np.ones(len(x)), u, np.tanh(u @ m["w"] + m["b"])]


def correction(d, m):
    v = np.abs(d)
    shift = design(features(d), m) @ m["coef"]
    return np.where(v > 0.08, d * np.exp(np.clip(shift, -0.65, 0.65)), 0j)


@lru_cache(None)
def model():
    with np.load(HERE / "pace.npz") as d:
        return dict(d)


def adjust(raw):
    m = model()
    d = np.diff(raw, prepend=raw[0])
    return (1 - m["alpha"]) * steps(raw) + m["alpha"] * correction(d, m)


def capture(st, t, raw, obs, p, level, net):
    _, data, arrival = st.factors(t, raw, obs, p, level, net)
    x, lab, _ = st.signals(t, raw, p, level, data, arrival, True)
    y = st.solve(x, lab, False)
    h = st.surface.floor(p, level)[1]
    # Only columns 0 and 2:5 of y go to the progress model, never the revised history.
    return np.c_[x, lab, y[:, 0], y[:, 2:5], data[:, 4:8], raw.real, raw.imag, h], y
