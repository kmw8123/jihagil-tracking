"""A small Tyrex hand / pocket running development split. A trains, B validates."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat
from sklearn.ensemble import ExtraTreesRegressor

from carry_distance import history, model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = '8ad1100294465251560723c3bfa4e823e9feed52'
BASE = f'https://raw.githubusercontent.com/tyrex-team/benchmarks-attitude-smartphones/{REV}/datasets/'
FILES = ('ref.mat', 'accelerometer.txt', 'gyroscope-calibrated.txt', 'timeAlignment.txt')
MODES = ('pocket', 'hand')
HORIZONS = (1, 3, 5)
HZ = 60


def source(i, key):
    if i not in range(4) or key not in FILES:
        raise ValueError('Only the two declared development participants')
    name = ('Guillaume', 'Jakob')[i//2]+'_Nexus5_NoDist_Running'+MODES[i%2].title()
    return BASE+('qualisys/'+name+'.mat' if key == 'ref.mat' else 'android/'+name+'/'+key)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(i, key):
    url = source(i, key)
    name = f'run{i}-{key}'
    length, sha = json.loads((HERE/'manifest.json').read_text('utf8'))[name]
    cache = Path(os.environ['JIHAGIL_DATA'])/'carry-evidence01'
    path = cache/name
    if path.resolve().is_relative_to(ROOT) or not path.resolve().is_relative_to(cache.resolve()):
        raise ValueError('External cache required')
    if not path.exists():
        with urlopen(url, timeout=40) as f:
            data = f.read(length+1)
        if len(data) != length or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('Unexpected source')
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if path.stat().st_size != length or digest(path) != sha:
        raise ValueError('Unexpected cache file')
    return path


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rounded(q):
    return round(float(q), 5)


def align(acc, gyro, offset):
    # Use only information received by the current IMU event.
    for z in (acc, gyro):
        gap = np.diff(z[:, 0])
        if z.shape[1] != 4 or not np.isfinite(z).all() or gap.min() <= 0. or gap.max() > .08:
            raise ValueError('Bad IMU clock')
    t = np.union1d(acc[:, 0], gyro[:, 0])
    t = t[(t >= max(acc[0, 0], gyro[0, 0])) & (t <= min(acc[-1, 0], gyro[-1, 0]))]
    def last(z):
        return z[z[:, 0].searchsorted(t, side='right')-1, 1:]
    return np.c_[t+offset, last(acc), last(gyro)]


def sync(rotation, valid, gyro, offset):
    # Angular speed is invariant under fixed changes of axes. This is QA only.
    dt = 1./HZ
    dot = (rotation[1:]*rotation[:-1]).sum(1)
    ref = np.arccos(np.clip((dot-1.)*.5, -1., 1.))/dt
    t = (np.arange(len(ref))+.5)*dt
    use = valid[1:] & valid[:-1] & (t >= gyro[0, 0]+offset+.5) & (t <= gyro[-1, 0]+offset-.5)
    omega = norm(gyro[:, 1:])
    def corr(lag):
        w = np.interp(t[use], gyro[:, 0]+offset+lag/1000., omega)
        return np.corrcoef(ref[use], w)[0, 1]
    shifts = np.arange(-500, 501, 5)
    values = np.array([corr(k) for k in shifts])
    best = int(values.argmax())
    return dict(published_s=rounded(offset), original_corr=rounded(values[100]),
                peak_corr=rounded(values[best]), peak_shift_ms=int(shifts[best]),
                checked_pairs=int(use.sum()),
                usable=bool(values[best] >= .90 and abs(shifts[best]) <= 100))


def imu_features(imu, horizon):
    # One feature row per completed second. No reference sample enters this function.
    x = model.inputs(imu, np.arange(1, horizon+1, dtype=float))
    prior = model.predictions(history.contextual(x), history.weights(), 'history').mean(0)
    return x, prior


def session(i):
    ref, acc_file, gyro_file, shift = [fetch(i, k) for k in FILES]
    raw = loadmat(ref, simplify_cells=True)
    meta, = [v for k, v in raw.items() if not k.startswith('_')]
    body = meta['RigidBodies']
    pos, rot = body['Positions'].T/1000., body['Rotations'].T
    assert meta['FrameRate'] == HZ and pos.shape == (int(meta['Frames']), 3)
    assert rot.shape == (len(pos), 9)
    offset = float(np.loadtxt(shift))
    acc, gyro = np.loadtxt(acc_file), np.loadtxt(gyro_file)
    imu = align(acc, gyro, offset)
    times = np.arange(len(pos))/HZ
    declared = np.zeros(len(pos), bool)
    if i == 3:
        declared = (times >= 36.) & (times <= 47.5)
    xyz_ok = np.isfinite(pos).all(1)
    valid = xyz_ok & np.isfinite(rot).all(1) & ~declared
    diff = norm(np.diff(pos, axis=0))
    jumps = diff > .20
    valid[1:] &= ~jumps
    valid[:-1] &= ~jumps
    triple = valid[2:] & valid[1:-1] & valid[:-2]
    dev = norm(pos[1:-1]-.5*(pos[2:]+pos[:-2]))[triple]*1000.
    quality = sync(rot, valid, gyro, offset)
    q = dict(acc_samples=len(acc), gyro_samples=len(gyro), frames=len(pos),
             xyz_finite=int(xyz_ok.sum()), marked_bad=int(declared.sum()), frames_used=int(valid.sum()),
             max_sensor_gap_ms=rounded(1000.*max(np.diff(x[:, 0]).max() for x in (acc, gyro))),
             pos_span_m=np.ptp(pos[valid],axis=0).round(3).tolist(), jumps_over_20cm=int(jumps.sum()),
             midpoint_median_mm=rounded(np.median(dev)), midpoint_p95_mm=rounded(np.percentile(dev, 95)),
             max_speed_mps=rounded(diff[valid[1:] & valid[:-1]].max()*HZ), sync=quality)
    if not quality['usable']:
        return q, None
    end = int(np.floor(min(times[-1], imu[-1, 0])))
    if imu[0, 0] > 0.:
        raise ValueError('IMU does not span the start')
    x, old = imu_features(imu, end)
    # Prefix check includes the pre-trained model's temporal context.
    half = end//2
    cut_x, cut_old = imu_features(imu[imu[:, 0] <= half], half)
    np.testing.assert_allclose(x[:half], cut_x, rtol=0., atol=1.e-6)
    np.testing.assert_allclose(old[:half], cut_old, rtol=0., atol=1.e-5)
    return q, dict(x=x, old=old, pos=pos, valid=valid, end=end)


def reference(row, first, h, shift=0):
    p = row['pos']
    t = first*HZ+shift
    stop = t+h*HZ
    if t < 0 or stop >= len(p) or not row['valid'][t:stop+1].all():
        return None
    q = p[t:stop+1:HZ, :2]
    return norm(q[-1]-q[0]), norm(np.diff(q, axis=0)).sum()


def windows(row, h, train=False):
    for first in range(2, row['end']-h+1, 1 if train else h):
        y = reference(row, first, h)
        if y is not None:
            yield first, row['x'][first:first+h].ravel(), y


def fit(rows):
    fitted = {}
    for h in HORIZONS:
        samples = [w for row in rows for w in windows(row, h, train=True)]
        x = np.stack([s[1] for s in samples])
        y = np.array([s[2][0] for s in samples])
        reg = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=5, random_state=20261222,
                                  n_jobs=1).fit(x, y)
        fitted[h] = reg, float(y.mean()), len(x)
    return fitted


def stats(error):
    return dict(mae_m=rounded(abs(error).mean()), bias_m=rounded(error.mean()),
                p90_m=rounded(np.percentile(abs(error), 90)))


def evaluate(rows, trained, h):
    values, sensitivity = [], []
    reg, baseline, _ = trained[h]
    unit, constant, _ = trained[1]
    for row in rows:
        parts = list(windows(row, h))
        if not parts:
            continue
        x = np.stack([s[1] for s in parts])
        direct = reg.predict(x)
        seconds = unit.predict(row['x'])
        for pred, (first, _, (chord, path)) in zip(direct, parts, strict=True):
            use = slice(first, first+h)
            values.append((chord, path, pred, seconds[use].sum(), row['old'][use].sum()))
            alt = [reference(row, first, h, shift) for shift in (-3, 3)]
            if None not in alt:
                sensitivity.append([pred-chord, pred-alt[0][0], pred-alt[1][0]])
    if not values:
        return dict(n=0)
    chord, path, pred, learned, prior = np.array(values).T
    sensitivity = np.array(sensitivity)
    return dict(n=len(values), displacement=dict(mean_m=rounded(chord.mean()),
                constant=stats(baseline-chord), fitted=stats(pred-chord)),
                sum_1s=dict(mean_m=rounded(path.mean()), constant=stats(constant*h-path),
                            fitted=stats(learned-path), wu=stats(prior-path)),
                sensitivity=dict(n=len(sensitivity), mae_m=np.abs(sensitivity).mean(0).round(5).tolist()))


def main():
    quality, origin, train = {}, set(), []
    for i in (0, 1):
        q, r = session(i)
        quality['A_'+MODES[i]] = q
        if r is not None:
            train.append(r)
        origin.add(digest(fetch(i, 'ref.mat')))
    fitted = fit(train)
    dev = {}
    for i in (2, 3):
        if digest(fetch(i, 'ref.mat')) in origin:
            raise ValueError('Repeated source')
        q, r = session(i)
        quality['B_'+MODES[i-2]] = q
        if r is not None:
            dev[MODES[i-2]] = [r]
    scores = {k:{str(h):evaluate(rows, fitted, h) for h in HORIZONS}
              for k, rows in dict(dev, all=[r[0] for r in dev.values()]).items()}
    report = dict(revision=REV, quality=quality, training={str(h):{'mean':rounded(avg), 'windows':n}
                  for h, (_,avg,n) in fitted.items()}, development=scores)
    out = HERE/'results.json'
    if out.exists():
        if report != json.loads(out.read_text('utf8')):
            raise RuntimeError('Unexpected result drift')
    else:
        out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
    for k,q in scores.items():
        print(k,[(h,v['n'],v['displacement']['fitted']['mae_m'],v['sum_1s']['fitted']['mae_m'])
                 for h,v in q.items()])


if __name__ == '__main__':
    main()
