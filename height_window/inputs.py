"""Predict first and consume marker files in a separate stage. No spatial input to the trees."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from perfloc_track import raw, marks, turns
from tracking.filter import floor_track
from heading_drift.train import geo
from .model import (HERE, ARMS, LAGS, SCALE, VAL, require, sensor, capture,
                    delayed, residuals, source, read)


def sha(f):
    with f.open('rb') as h:
        return hashlib.file_digest(h, 'sha256').hexdigest()


def screens():
    root = Path(os.environ['LOCALAPPDATA']) / 'Jihagil' / 'temporal-vote-v1'
    index = root / 'index.json'
    require(sha(index) == read(HERE / '../temporal_vote/freeze.json')['index'], 'Cache index')
    return root, read(index)


def view(cache, site, i, mode):
    root, sig = cache
    name = f'screen-{mode}-{site}-{i}.npz'
    require(mode in ('research', 'none') and site in VAL and 0 <= i < VAL[site], 'Scope')
    require(sha(root / name) == sig[name], 'Control trajectory')
    with np.load(root / name, allow_pickle=False) as z:
        return z['t'], z['origin'], z['cautious']


def prefix(data, t, p, imu, models):
    n = len(t) // 2
    truncated = {k: a[a[:, 0] <= t[n-1]] for k, a in data.items()}
    P, X = sensor(truncated, t[:n])
    np.testing.assert_array_equal(P, p[:n])
    np.testing.assert_allclose(X, imu[:n], atol=1e-9, rtol=0)
    for lag in LAGS:
        a = residuals(P, X, models, lag)
        b = residuals(p, imu, models, lag)
        for mode in ARMS:
            np.testing.assert_allclose(a[mode], b[mode][:n], atol=1.e-9, rtol=0)


def nist(models):
    raw.ready()
    out = {}
    for task in raw.TASKS:
        for dev in raw.DEVICES:
            channels = raw.load(task, dev)
            start = marks.start(task, dev)[0]
            t, original, _ = turns.predict(channels, start)
            forecasts = {}
            if len(t):
                data = {}
                for k in ('PRES', 'ACCE', 'GYRO'):
                    a = channels[k].copy()
                    a[:, 0] = (np.rint(a[:, 0] * 1000.) - round(start * 1000.)) * .001
                    data[k] = a
                p, x = sensor(data, t)
                prefix(data, t, p, x, models)
                for lag in LAGS:
                    # The historical bias at the received tick is available at this time.
                    base = delayed(original['both'], lag)
                    r = residuals(p, x, models, lag)
                    forecasts[lag] = {k: base + delta for k, delta in r.items()}
            out[task, dev] = (start, t, forecasts)
    return out


def levels(p, x, models, mapdata, initial, lag):
    r = residuals(p, x, models, lag)
    past = delayed(p, lag)
    result = {}
    for k, delta in r.items():
        values = past * np.exp(-delta / SCALE)
        q = floor_track(dict(p=values), mapdata, initial)[:, 1]
        q[~np.isfinite(values[1:])] = np.nan
        result[k] = q
    return result


def ipin(models):
    cache = screens()
    out = {}
    for site, count in VAL.items():
        mapdata = geo(site)[0]
        for i in range(count):
            t, origin, a = view(cache, site, i, 'research')
            other, center, b = view(cache, site, i, 'none')
            np.testing.assert_array_equal(t, other)
            np.testing.assert_array_equal(center, origin)
            with np.load(source((site, 'validation', i)), allow_pickle=False) as f:
                launch = f['POSI'][0]
            np.testing.assert_allclose(t, launch[0] + .5 * np.arange(1, len(t) + 1), atol=1e-7, rtol=0)
            data = capture(site, 'validation', i)
            clock = np.r_[launch[0], t]
            p, x = sensor(data, clock)
            vertical = {}
            if np.isfinite(p[0]):
                prefix(data, clock, p, x, models)
                for lag in LAGS:
                    vertical[lag] = levels(p, x, models, mapdata, launch[3], lag)
            else:
                require(not np.isfinite(p).any(), 'Late pressure availability')
            out[site, i] = (t, origin, dict(research=a, none=b), vertical)
    return out
