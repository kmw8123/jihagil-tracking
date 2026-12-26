"""Causal correction for relative pressure. No clock or label from the future is an input."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from tracking.motion import median_pressure
from signal_match.train import N, VAL, source

HERE = Path(__file__).resolve().parent
LAGS = (0, 4)  # half-second ticks
ARMS = ('prior', 'linear', 'pressure', 'combined')
SCALE = 8434.5


def require(x, note):
    if not x:
        raise ValueError(note)


def stamp(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def save(name, obj):
    path = HERE / name
    if path.exists():
        require(read(path) == obj, 'Frozen result changed ' + name)
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(obj, allow_nan=False, indent=2) + '\n')


def capture(site, part, index):
    require(part in ('train', 'validation') and 0 <= index < (N if part == 'train' else VAL)[site],
            'Development scope')
    with np.load(source((site, part, index)), allow_pickle=False) as file:
        return {k: file[k] for k in ('PRES', 'ACCE', 'GYRO')}


def moments(events, t):
    require(np.all(np.diff(events[:, 0]) >= 0), 'Sensor order')
    signal = np.linalg.norm(events[:, 1:], axis=1)
    sums = np.r_[0., np.cumsum(signal)]
    squares = np.r_[0., np.cumsum(signal ** 2)]
    after = np.searchsorted(events[:, 0], t, side='right')
    out = []
    for seconds in (1., 3.):
        before = np.searchsorted(events[:, 0], t - seconds, side='right')
        count = after - before
        mean = (sums[after] - sums[before]) / np.maximum(count, 1)
        var = (squares[after] - squares[before]) / np.maximum(count, 1) - mean * mean
        out.extend([mean, np.sqrt(np.maximum(0., var)), (count >= 5 * seconds).astype(float)])
    return np.column_stack(out)


def sensor(data, t):
    p = data['PRES']
    require(np.all(np.diff(p[:, 0]) >= 0) and np.all(p[:, 1] > 0), 'Pressure order')
    present = median_pressure(p, t)
    imu = np.column_stack([moments(data[k], t) for k in ('ACCE', 'GYRO')])
    return present, imu


def delayed(v, lag):
    require(lag in LAGS, 'Lag')
    return v[np.maximum(0, np.arange(len(v)) - lag)]


def design(p, imu, lag):
    require(len(p) == len(imu), 'Clock')
    index = np.arange(len(p)) - lag
    history = index[:, None] - np.arange(9)
    win = p[np.maximum(0, history)]
    valid = (index >= 8) & np.isfinite(win).all(1) & (win > 0).all(1)
    clean = np.where(valid[:, None], win, 1.)
    rel = SCALE * np.log(clean / clean[:, :1])
    dif = np.diff(rel, axis=1)
    features = np.column_stack([rel[:, [1, 2, 4, 6, 8]], np.ptp(rel, axis=1), np.std(rel, axis=1), np.std(dif, axis=1)])
    return np.column_stack([features, imu]), valid


def training():
    for site, count in N.items():
        for i in range(count):
            raw = capture(site, 'train', i)
            p = raw['PRES']
            if not len(p):
                yield None
                continue
            times = np.arange(p[0, 0], p[-1, 0], .5)
            yield sensor(raw, times)


def train():
    pool = {lag: [] for lag in LAGS}
    totals = Counter()
    for item in training():
        totals['walks'] += 1
        if item is None:
            totals['noPressure'] += 1
            continue
        p, imu = item
        for lag in LAGS:
            x, valid = design(p, imu, lag)
            # Only here does the target read the pressure median at t+1.
            i = np.arange(8 + lag, len(p) - 2, 4)
            use = i[valid[i] & np.isfinite(p[i + 2])]
            if not len(use):
                continue
            y = SCALE * np.log(p[use - lag] / p[use + 2])
            w = 1. + np.minimum(4., 4. * np.abs(y))
            pool[lag].append((x[use], y, w / w.sum()))
    require(totals['walks'] == 311, 'Training scope')
    models, info = {}, {}
    for lag in LAGS:
        x, y, w = (np.concatenate(col) for col in zip(*pool[lag], strict=True))
        require(x.shape == (len(y), 20) and np.isfinite(x).all(), 'Feature shape')
        info[str(lag)] = dict(used=len(pool[lag]), windows=len(y), trees={})
        for arm, width in [('pressure', 8), ('combined', 20)]:
            model = ExtraTreesRegressor(n_estimators=64, max_depth=9, min_samples_leaf=24,
                max_features=.7, random_state=20261226, n_jobs=1).fit(x[:, :width], y, sample_weight=w)
            h = hashlib.sha256()
            for tree in model.estimators_:
                for k in ('feature', 'threshold', 'children_left', 'children_right', 'value'):
                    h.update(getattr(tree.tree_, k).tobytes())
            models[lag, arm] = model
            info[str(lag)]['trees'][arm] = h.hexdigest()
    return models, dict(counts=dict(totals), conditions=info)


def residuals(p, imu, models, lag):
    x, valid = design(p, imu, lag)
    seconds = 1. + lag / 2.
    out = {'prior': np.zeros(len(p)), 'linear': x[:, 2] * seconds / 2.}
    for arm in ('pressure', 'combined'):
        model = models[lag, arm]
        a = out[arm] = np.zeros(len(p))
        if valid.any():
            a[valid] = model.predict(x[valid, :model.n_features_in_])
    for a in out.values():
        np.clip(a, -2. * seconds, 2. * seconds, out=a)
        a[~valid] = 0.
    return out
