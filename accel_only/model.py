"""Causal scalar speed from total acceleration, in m/s. Runtime needs only NumPy."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 50
SAMPLES = 2 * RATE
MAX_AGE = 0.08
G = 9.80665
LAGS = (5, 10, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39)
FEATURES = 2 * (10 + len(LAGS))
VERSION = 'mag50-v1'


@lru_cache(maxsize=1)
def weights():
    d = json.loads((HERE / 'weights.json').read_text(encoding='utf8'))
    if d['version'] != VERSION or len(d['mean']) != FEATURES:
        raise ValueError('Incompatible accelerometer model')
    return (np.asarray(d['mean']), np.asarray(d['std']),
            tuple((np.asarray(a), np.asarray(b)) for a, b in d['layers']))


def _history(acc, t):
    """Yield at most 1024 query windows per block. Only preceding samples are used."""
    if acc.ndim != 2 or acc.shape[1] != 4:
        raise ValueError('acc must be an N by 4 array of seconds, ax, ay, az')
    if not len(acc) or not len(t):
        return
    ts = acc[:, 0]
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) < 0):
        raise ValueError('Acceleration times must be finite and nondecreasing')
    magnitude = np.linalg.norm(acc[:, 1:], axis=1)
    first = int(np.searchsorted(ts, ts[0], side='right') - 1)
    ticks = np.arange(SAMPLES - 1, -1, -1) / RATE
    for start in range(0, len(t), 1024):
        end = t[start:start+1024]
        grid = end[:, None] - ticks
        idx = np.searchsorted(ts, grid, side='right') - 1
        early = idx < 0
        idx[early] = first
        m = magnitude[idx]
        # Only initial padding before the first sample. Never pad over a real gap.
        good = (early | (grid - ts[idx] <= MAX_AGE + 1e-9)) & np.isfinite(m)
        ok = (end >= ts[0] + 1.) & np.isfinite(end) & good.all(axis=1)
        # Reject zero packets and signals with grossly incompatible units.
        recent = np.mean(m[:, -RATE:], axis=1)
        ok &= (recent >= .25 * G) & (recent <= 4. * G)
        if np.any(ok):
            yield start + np.flatnonzero(ok), m[ok]


def _features(m):
    delta = m - G
    x = np.sign(delta) * np.log1p(np.abs(delta))
    values = []
    for width in (RATE, SAMPLES):
        z = x[:, -width:]
        center = z.mean(axis=1)
        v = z - center[:, None]
        sd = z.std(axis=1)
        d = np.diff(z, axis=1)
        values.extend([center, sd, np.sqrt((z*z).mean(axis=1)), abs(z).max(axis=1),
                       abs(z).mean(axis=1), abs(d).mean(axis=1), d.std(axis=1)])
        values.extend(np.quantile(z, [.1, .5, .9], axis=1))
        for lag in LAGS:
            values.append((v[:, :-lag]*v[:, lag:]).mean(axis=1)/(sd*sd + 1e-3))
    return np.column_stack(values)


def _quiet(m):
    # Suppress drift for a nearly static device under Earth's gravity.
    recent = m[:, -RATE:]
    return (recent.std(axis=1) < .06) & (abs(recent.mean(axis=1) - G) < .35)


def _predict(x, quiet, model):
    mu, sd, layers = model
    z = np.clip((x - mu)/sd, -6., 6.)
    for i, (w, b) in enumerate(layers):
        z = z @ w + b
        if i < len(layers)-1:
            z = np.maximum(z, 0.)
    return np.where(quiet, 0., np.clip(z.ravel(), 0., 4.))


def speed(acc, t):
    """Return float values and boolean validity, each the shape of t.

    acc: time-ordered (n,4) [seconds, ax, ay, az], total Android acceleration
         including gravity in m/s². Keep at least 2.1 s of samples when streaming.
    t: query time(s) in seconds, on the same clock. Each output estimates mean
       horizontal speed during the preceding second. Invalid outputs are zeros
       with valid=False and must not be interpreted as stationary observations.
    Duplicate times use the last observation, including startup padding.
    """
    q = np.asarray(t, dtype=float)
    y = np.zeros(q.size, float)
    valid = np.zeros(q.size, bool)
    for idx, m in _history(np.asarray(acc, dtype=float), q.ravel()):
        y[idx] = _predict(_features(m), _quiet(m), weights())
        valid[idx] = True
    return y.reshape(q.shape), valid.reshape(q.shape)
