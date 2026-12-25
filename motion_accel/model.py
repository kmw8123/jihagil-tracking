"""One causal accelerometer model. Inputs and labels are deliberately separate."""
import csv
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from graph_walker.data import SCALE, SENSORS, stream
from graph_walker.fetch import ROOT, verify
from graph_walker.pace import cadence, speed
from pace_sources.wu import _selected, _local_array, _update, _labels, LOCK, check
from carry import fetch as wu
from pace_transfer.model import fit

DT = .25


def features(a):
    """Input [elapsed seconds,x,y,z], m/s² including gravity. No angles or labels."""
    check(a.ndim == 2 and a.shape[1] == 4 and len(a) > 1 and np.isfinite(a).all() and
          np.all(np.diff(a[:, 0]) >= 0) and a[0, 0] >= 0, 'Invalid acceleration clock')
    t = a[:, 0]
    ticks = np.arange(1, int(np.floor(t[-1] / DT)) + 1) * DT
    check(len(ticks), 'Short trace')
    grid = np.arange(int(np.floor(t[-1] * 50)) + 1) / 50.
    j = np.searchsorted(t, grid, side='right') - 1
    fresh = (j >= 0) & (grid - t[j] < .100 - 1e-10)
    right = np.searchsorted(grid, ticks, side='right')
    stale = np.r_[0, (~fresh).cumsum()]
    ok = stale[right] == stale[np.r_[0, right[:-1]]]
    last = np.searchsorted(t, ticks, side='right') - 1
    ok &= (last >= 0) & (ticks - t[last] < .100 - 1e-10)
    # Reject gaps spanning at least 100 ms even if a 50 Hz point misses the gap.
    gaps = np.r_[0, 0, (np.diff(t) >= .100 - 1e-10).cumsum()]
    end = last + 1
    ok &= gaps[end] == gaps[np.r_[0, end[:-1]]]
    samples = np.column_stack((grid[fresh], a[j[fresh], 1:4]))
    check(len(samples), 'No sensor samples')
    stamp = samples[:, 0]
    v = np.linalg.norm(samples[:, 1:], axis=1) - 9.81
    right = np.searchsorted(stamp, ticks, side='right')
    parts = []
    for span in (.5, 1.5):
        left = np.searchsorted(stamp, ticks - span, side='right')
        size = np.maximum(1, right - left)

        def mean(values):
            total = np.r_[0, np.cumsum(values)]
            return (total[right] - total[left]) / size

        parts.extend([np.minimum(5, mean(abs(v))), np.sqrt(np.maximum(0, mean(v*v) - mean(v)**2)),
                      mean(abs(np.diff(v, prepend=v[0]))), mean(np.r_[0, v[1:]*v[:-1] < 0])])
    obs = SimpleNamespace(sensors={"TotalAcceleration": samples})
    x = np.column_stack([*parts, cadence(obs, ticks)])
    check(x.shape == (len(ticks), 16) and np.isfinite(x).all(), 'Invalid accelerometer features')
    return ticks, x, ok


def predict(model, a):
    t, x, ok = features(a)
    v = speed((t, x, None, ok, None), model)
    return t, np.where(ok, v, np.nan), ok


def graph(split):
    # The general transfer loader reads all batch manifests. Use explicit allowed lists here.
    check(split in ("train", "val"), 'Unsupported development group')
    area, count = (1, 42) if split == "train" else (2, 64)
    path = ROOT / f"batch_FF_{area}.csv"
    verify(path)
    with path.open(encoding="utf-8-sig") as f:
        manifest = [r for r in csv.DictReader(f) if int(r["Include"])]
    check(len({r["Trajectory Name"] for r in manifest}) == len(manifest) == count,
          'Changed number of walks')
    with ZipFile(ROOT / 'IMU.zip') as sensor, ZipFile(ROOT / 'Ground Truths.zip') as answers:
        for r in manifest:
            check(r["JSON Name"] == f"FF_p{area}.json", 'Invalid source region')
            name = r["Trajectory Name"]
            a = stream(sensor.read(f"IMU/{name}/TotalAcceleration.csv"), SENSORS["TotalAcceleration"])
            y = stream(answers.read(f"Ground Truths/{name}.csv"), (0,1,2))
            check(np.all(np.diff(y[:, 0]) > 0), 'Invalid marker clock')
            anchor = np.array([float(v) for v in r['Direction Anchor'].strip('()').split(',')])
            use = (np.arange(len(y)) >= 2) & np.any(y[:, 1:3] != anchor, axis=1)
            yield a, y[:, 0], y[:, 1:3] * SCALE[area], use


def optical(split):
    from collections import Counter
    from hashlib import sha256

    check(split in ("train", "val"), 'Unsupported development group')
    with ZipFile(wu.ARCHIVE) as z:
        selected = _selected(z, split)
        sessions = Counter(r[2] for r in selected)
        h = sha256()
        for idx, key, person, carry, pace in selected:
            rows = _local_array(z, idx, key)
            _update(h, rows)
            a = np.ascontiguousarray(rows[:, :4])
            ticks = np.arange(1, int(np.floor(a[-1,0] / DT)) + 1) * DT
            y = _labels(a[:, 0], rows[:, 7:9], ticks)[0]
            yield a, y, sessions[person], carry, pace
        check(h.hexdigest() == LOCK[split], 'WU split checksum changed')


def _train_rows(source):
    if source == 'graph':
        for a, stamps, xy, _ in graph('train'):
            t, x, ok = features(a)
            j = np.searchsorted(stamps, t, side='right') - 1
            valid = ok & (j >= 0) & (j+1 < len(stamps))
            y = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(stamps)
            v = y[j[valid]]
            legal = np.isfinite(v) & (v > 0) & (v < 3.)
            check(legal.any(), 'No training markers')
            yield x[valid][legal], v[legal], np.ones(legal.sum()) / legal.sum()
    elif source == 'wu':
        for a, y, count, _, _ in optical('train'):
            t, x, ok = features(a)
            valid = ok & np.isfinite(y) & (y >= 0) & (y < 3.)
            check(valid.any(), 'No training labels')
            yield x[valid], y[valid], np.ones(valid.sum()) / (count * valid.sum())
    else:
        raise ValueError('Unknown source')


def train():
    data, info = [], {}
    for key, expected in (('graph', 42), ('wu', 73)):
        rows = list(_train_rows(key))
        check(len(rows) == expected, 'Training count changed')
        x, y, w = (np.concatenate(s) for s in zip(*rows))
        check(x.shape == (len(y), 16) and np.isfinite(x).all() and (w > 0).all(), 'Training arrays')
        info[key] = {"walks": len(rows), "ticks": len(y), "weight": .5}
        data.append((x, y, w / w.sum()))
    return fit(data), info
