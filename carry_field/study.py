"""Single-room, causal magnetic observations. No test reader or downloads."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import zlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from carry import fetch as wu
from run_motion import source as ox

HERE = Path(__file__).resolve().parent
METERS = (1, 2, 3, 5)
MODELS = ('center', 'magnitude', 'field')


def features(t, acc, mag):
    """Half-second ticks, 3 x 12 features, availability. Only causal inputs."""
    t, acc, mag = [np.asarray(v, float) for v in (t, acc, mag)]
    if (t.ndim != 1 or not len(t) or t[0] != 0 or not np.isfinite(t).all()
            or np.any(np.diff(t) < 0) or acc.shape != (len(t), 3) or mag.shape != acc.shape):
        raise ValueError('Expected aligned three-axis measurements starting at zero')
    ticks = np.arange(1, int(t[-1]*2)+1)*.5
    # Query a 50 Hz grid and never take the next observation, even on ties.
    grid = np.arange(1, len(ticks)*25+1)/50.
    j = t.searchsorted(grid, side='right')-1
    a, m = acc[j], mag[j]
    live = ((grid-t[j] <= .045) & np.isfinite(a).all(1) & np.isfinite(m).all(1)
            & (np.linalg.norm(m, axis=1) > 0.))
    a = np.where(live[:, None], a, 0.)
    m = np.where(live[:, None], m, 0.)
    # Estimate up from the last ten acceleration samples. Do not use its
    # length as a motion cue. Rotate field onto the same device-frame axis.
    cs = np.vstack([np.zeros(3), a.cumsum(0)])
    k = np.arange(1, len(a)+1)
    up = cs[k]-cs[(k-10).clip(0)]
    norm = np.linalg.norm(up, axis=1)
    vert = (up*m).sum(1)/norm.clip(1.e-8)
    size = np.linalg.norm(m, axis=1)
    horiz = np.sqrt(np.maximum(size**2-vert**2, 0.))
    raw = np.column_stack((size, vert, horiz))
    live &= norm > 1.e-8
    ends = np.arange(24, len(a), 25)
    valid = live[ends].copy()
    parts = []
    for width in (10, 40, 100):
        ix = ends[:, None]-np.arange(width)
        # Repeat only the first sample to pad a short initial history.
        ix = ix.clip(0)
        valid &= live[ix].all(1)
        w = raw[ix]
        parts += [w.mean(1), w.std(1), np.ptp(w, axis=1), w[:, 0]-w[:, -1]]
    out = np.stack(parts, 2).astype('f4')
    out[~valid] = 0.
    return ticks, out, valid


def measured(t, xy, ticks):
    good = np.isfinite(xy).all(1)
    clock = t[good]
    ix = clock.searchsorted(ticks, side='right')-1
    if np.any(ix < 0) or np.any(ticks-clock[ix] > .0200001):
        raise ValueError('Missing synchronized position')
    return xy[good][ix]


@dataclass
class Session:
    place: str
    pace: str
    fold: int
    fingerprint: bytes
    x: np.ndarray
    live: np.ndarray
    y: np.ndarray


def session(place, pace, fold, t, acc, mag, xy):
    ticks, x, valid = features(t, acc, mag)
    # Compare with a genuine truncated input to detect look-ahead.
    k = len(ticks)//2
    cut = t.searchsorted(ticks[k], side='right')
    ct, cx, cv = features(t[:cut], acc[:cut], mag[:cut])
    np.testing.assert_array_equal(ct, ticks[:len(ct)])
    np.testing.assert_array_equal(cx, x[:len(ct)])
    np.testing.assert_array_equal(cv, valid[:len(ct)])
    key = sha256(np.column_stack((acc, mag)).astype('<f4').tobytes()).digest()
    return Session(place, pace, fold, key, x, valid, measured(t, xy, ticks))


def wu_rows():
    if wu.ARCHIVE.stat().st_size != wu.SIZE:
        raise ValueError('Unexpected WUDataset archive size')
    names = ['timestamp'] + [f'phone_{axis}_{kind}' for kind in ('accel', 'mag')
                             for axis in 'xyz'] + ['x_head1', 'y_head1']
    with ZipFile(wu.ARCHIVE) as z:
        for part, expected in [('train', range(1, 9)), ('val', range(9, 11))]:
            seen = set()
            for _, name in wu.select(z, part):
                _, person, placement, pace, *_ = name.split('/')
                if placement != 'hand_hold' and not placement.endswith('_pocket'):
                    continue
                subject = int(person[7:])
                if subject not in expected or pace not in ('slow', 'normal', 'fast'):
                    raise ValueError('Unexpected person or pace')
                seen.add(subject)
                with z.open(name) as src:
                    d = pd.read_csv(src, usecols=names, engine='c')[names].to_numpy(float)
                place = 'hand' if placement == 'hand_hold' else 'pocket'
                yield session(place, pace, int(part == 'val'), (d[:, 0]-d[0, 0])/1000.,
                              d[:, 1:4], d[:, 4:7], d[:, 7:9])
            if seen != set(expected):
                raise ValueError('Missing WUDataset participant')


class OxfordCache:
    """Use the existing selection helper without invoking its network reader."""
    pairs = ox.Oxford.pairs

    def __init__(self):
        self.allowed = {mode+'/Train.txt' for mode in ox.MODES}
        self.zip = ZipFile(BytesIO((ox.LOCAL/'directory.bin').read_bytes()))

    def read(self, name):
        if name not in self.allowed or '/raw/' in name:
            raise ValueError('Only selected synchronized Train.txt pairs')
        info = self.zip.getinfo(ox.PREFIX+name)
        if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or info.file_size > 50_000_000:
            raise ValueError('Unexpected Oxford member')
        data = (ox.LOCAL/(sha256(name.encode()).hexdigest()+'.bin')).read_bytes()
        raw = zlib.decompress(data, -15) if info.compress_type == ZIP_DEFLATED else data
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            raise ValueError('Incorrect Oxford cache')
        return raw


def ox_rows():
    cache = OxfordCache()
    for mode in ox.MODES:
        for i, (imu, vi) in enumerate(cache.pairs(mode)):
            a = np.loadtxt(BytesIO(cache.read(imu)), delimiter=',')
            xy = np.loadtxt(BytesIO(cache.read(vi)), delimiter=',', usecols=(2, 3))
            if a.shape != (len(xy), 16):
                raise ValueError('Invalid synchronized Oxford logs')
            place = 'pocket' if mode == 'pocket' else 'hand'
            pace = 'running' if mode == 'running' else 'walking'
            yield session(place, pace, i, np.arange(len(a))/100.,
                          -9.80665*(a[:, 7:10]+a[:, 10:13]), a[:, 13:16], xy)


def folds(rows, dataset):
    if len({s.fingerprint for s in rows}) != len(rows):
        raise ValueError('Repeated sensor track')
    if dataset not in ('WU', 'OxIOD'):
        raise ValueError('Unknown dataset')
    parts = 2 if dataset == 'WU' else 5
    if {s.fold for s in rows} != set(range(parts)):
        raise ValueError('Incomplete development folds')
    for i in ([1] if dataset == 'WU' else range(parts)):
        train = [s for s in rows if s.fold != i]
        query = [s for s in rows if s.fold == i]
        if dataset == 'OxIOD' and (len(train), len(query)) != (12, 3):
            raise ValueError('Expected three Oxford conditions per fold')
        yield train, query


def predict(x, y, q, live):
    """Use no query reference, placement, timing or session identifiers."""
    pred = {'center': np.tile(y.mean(0), (len(q), 1))}
    for name, dims in [('magnitude', 1), ('field', 3)]:
        net = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=12, max_features=.7,
                                  n_jobs=1, random_state=721)
        net.fit(x[:, :dims].reshape(len(x), -1), y)
        coord = np.full((len(q), 2), np.nan)
        if live.any():
            coord[live] = net.predict(q[live, :dims].reshape(int(live.sum()), -1))
        pred[name] = coord
    return pred


def metrics(d):
    finite = np.isfinite(d)
    out = dict(missing=int((~finite).sum()), median_m=round(float(np.median(d[finite])), 4)
               if finite.any() else None)
    for threshold in METERS:
        out[f'within_{threshold}m_pct'] = round(100.*float(np.mean(d <= threshold)), 3)
    return out


def summarize(records):
    results = {}
    keys = {'all'}
    for s, _ in records:
        keys.update((s.place, s.place+'_'+s.pace))
    for group in sorted(keys):
        parts = [d for s, d in records if group in ('all', s.place, s.place+'_'+s.pace)]
        d = np.concatenate(parts)
        row = dict(logs=len(parts), ticks=len(d),
                   train_within_50cm_pct=round(100.*float((d[:, -1] <= .5).mean()), 3),
                   **{name: metrics(d[:, j]) for j, name in enumerate(MODELS)})
        row['field_beats_center_median_logs'] = int(sum(
            np.median(p[:, 2]) < np.median(p[:, 0]) for p in parts))
        results[group] = row
    return results


def evaluate(rows, dataset):
    records, sizes = [], []
    for train, query in folds(rows, dataset):
        x = np.concatenate([s.x[s.live] for s in train])
        y = np.concatenate([s.y[s.live] for s in train])
        q = np.concatenate([s.x for s in query])
        live = np.concatenate([s.live for s in query])
        sizes.append(dict(train_logs=len(train), train_ticks=len(x), query_logs=len(query)))
        estimates = predict(x, y, q, live)
        # Use query positions only once predictions for these logs are final.
        ref = np.concatenate([s.y for s in query])
        distance = [np.linalg.norm(estimates[k]-ref, axis=1) for k in MODELS]
        nearest = cKDTree(y).query(ref)[0]
        d = np.column_stack(distance+[nearest])
        per_log = np.split(d, np.cumsum([len(s.x) for s in query])[:-1])
        records.extend(zip(query, per_log, strict=True))
    return dict(folds=sizes, scores=summarize(records))


def main():
    files = ('study.py', 'PLAN.md', '../carry/fetch.py', '../run_motion/source.py')
    out = dict(code={name: sha256((HERE/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                     for name in files}, numpy=np.__version__, sklearn=sklearn.__version__)
    for dataset, loader in [('WU', wu_rows), ('OxIOD', ox_rows)]:
        rows = list(loader())
        print(dataset, len(rows), 'development logs', flush=True)
        out[dataset] = evaluate(rows, dataset)
        print(dataset, out[dataset]['scores']['all'], flush=True)
    (HERE/'results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n',
                                    encoding='utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
