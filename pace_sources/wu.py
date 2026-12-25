"""Local-only aligned speed windows. No identities, locations or filenames in model batches."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from carry import fetch as wu
from graph_walker.pace import cadence

DT = .25
PLACES = ('hand_hold', 'trouser_pocket', 'back_pocket', 'breast_pocket')
PACES = ('slow', 'normal', 'fast')
EXPECTED = {'train': (8, 73), 'val': (2, 26)}
LOCK = {'train': 'bb1ff6c2ccc85d30f0ea753a4e713643787931b91fe12a45bac1907110374d7a', 'val': '6bbf0fd5345f608327db49819391049b17873ea890a57dc116b81627f2622c25'}


def check(ok, note):
    if not ok:
        raise ValueError(note)


@dataclass(frozen=True, repr=False)
class Batch:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ok: np.ndarray
    imu_ok: np.ndarray
    weight: np.ndarray
    carry: str
    pace: str


def _selected(z, split):
    check(split in EXPECTED, 'Only prior training and validation groups are allowed')
    rows = []
    for index, key in wu.select(z, split):
        _, person, place, pace, *_ = key.split('/')
        if place not in PLACES:
            continue
        check(pace in PACES, 'Unexpected source condition')
        rows.append((index, key, person, 'hand' if place == 'hand_hold' else 'pocket', pace))
    check((len({row[2] for row in rows}), len(rows)) == EXPECTED[split], 'Split changed')
    return rows


def _archive_array(z, key):
    import pandas as pd

    fields = wu.COLS[:9]
    with z.open(key) as f:
        x = pd.read_csv(f, usecols=fields, engine='c')[fields].to_numpy(float)
    x[:, 0] = (x[:, 0] - x[0, 0]) / 1000.
    return x


def _local_array(z, index, key):
    file = wu.CACHE / 'local' / f'{index}.npy'
    if file.is_file():
        return np.load(file, allow_pickle=False)[:, :9]
    return _archive_array(z, key)


def _update(h, a):
    raw = np.array(a, dtype='<f8', order='C', copy=True)
    raw[np.isnan(raw)] = np.nan
    h.update(len(raw).to_bytes(8, 'little'))
    h.update(raw.tobytes())


def _features(a):
    # Keep the moment order and exact window edges of graph_walker.dev.features.
    # WU has no independent live phone gravity channel. Speed needs only these
    # two measured IMU channels. Never substitute optical orientation.
    t, acc, gyro = a[:, 0], a[:, 1:4], a[:, 4:7]
    tick = np.arange(1, int(np.floor(t[-1] / DT)) + 1) * DT
    right = np.searchsorted(t, tick, side='right')
    valid = (right > 0) & (tick - t[right - 1] < .20)
    parts = []
    for stream, offset in ((acc, 9.81), (gyro, 0.)):
        v = np.linalg.norm(stream, axis=1) - offset
        delta = np.abs(np.diff(v, prepend=v[0]))
        cross = np.r_[0, v[1:] * v[:-1] < 0]
        for width in (.5, 1.5):
            left = np.searchsorted(t, tick - width, side='right')
            count = np.maximum(1, right - left)

            def avg(values):
                total = np.r_[0, np.cumsum(values)]
                return (total[right] - total[left]) / count

            parts.extend((np.minimum(5, avg(abs(v))),
                          np.sqrt(np.maximum(0, avg(v*v) - avg(v)**2)), avg(delta), avg(cross)))
    obs = SimpleNamespace(sensors={'TotalAcceleration': np.column_stack((t, acc))})
    x = np.column_stack([*parts, cadence(obs, tick)])
    check(x.shape == (len(tick), 24) and np.isfinite(x).all(), 'Invalid features')
    return tick, x, valid


def _labels(t, xy, tick):
    # Training/scoring only. Choose the last valid position at each boundary.
    known = np.flatnonzero(np.isfinite(xy).all(axis=1))
    check(len(known) > 0, 'Missing optical track')
    edge = np.r_[0., tick]
    frame = np.searchsorted(t[known], edge, side='right') - 1
    ix = frame.clip(min=0)
    used = known[ix]
    fresh = (frame >= 0) & (edge - t[used] <= .0200001)
    jumps = np.linalg.norm(np.diff(xy[known], axis=0), axis=1) > .10
    gaps = np.diff(t[known]) > .0200001
    jump = np.diff(np.r_[0, jumps.cumsum()][ix]) > 0
    gap = np.diff(np.r_[0, gaps.cumsum()][ix]) > 0
    aligned = fresh[1:] & fresh[:-1]
    good = aligned & ~jump & ~gap
    displacement = np.diff(xy[used], axis=0)
    distance = np.linalg.norm(displacement, axis=1)
    return np.where(good, distance / DT, np.nan), displacement, ~aligned, jump, gap


def _batch(a, carry, pace, sessions):
    check(a.ndim == 2 and a.shape[1] == 9 and a[0, 0] == 0 and
          np.isfinite(a[:, :7]).all() and np.all(np.diff(a[:, 0]) > 0), 'Invalid IMU clock')
    t, x, imu = _features(a)
    y, *_ = _labels(a[:, 0], a[:, 7:9], t)
    ok = imu & np.isfinite(y)
    check(ok.any() and sessions > 0, 'No valid reference intervals')
    weight = ok.astype(float) / (int(ok.sum()) * sessions)
    return Batch(t, x, y, ok, imu, weight, carry, pace)


def batches(split):
    """Yield complete, chronologically ordered walks after validating the entire split."""
    check(split in EXPECTED, 'Unsupported split')
    check(wu.ARCHIVE.is_file() and wu.ARCHIVE.stat().st_size == wu.SIZE,
          'The verified local WUDataset archive is required')
    with ZipFile(wu.ARCHIVE) as z:
        selected = _selected(z, split)
        counts = Counter(row[2] for row in selected)
        h = sha256()
        result = []
        for index, key, person, carry, pace in selected:
            a = _local_array(z, index, key)
            _update(h, a)
            result.append(_batch(a, carry, pace, counts[person]))
        check(h.hexdigest() == LOCK[split], 'Local input does not match the verified split')
    yield from result
