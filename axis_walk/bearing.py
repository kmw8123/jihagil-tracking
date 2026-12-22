"""Causal screen-top direction, rotating-body bias and disjoint mounting calibration."""
from concurrent.futures import ProcessPoolExecutor
import re
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from field16 import magnetic, prepare as field
from outage import cache
from tracking.train import xy
from uah_trial import calibration, development
from uah_trial.odometry import _read, _sample
from . import HERE, stamps
from .prepare import LOCAL, sv

MANIFEST = LOCAL/'bearing-cache.json'
REPORT = HERE/'bearing.json'


def source():
    return stamps('bearing.py ../field16/magnetic.py ../field16/prepare.py '
                  '../tracking/motion.py ../tracking/train.py ../outage/cache.py '
                  '../uah_trial/odometry.py ../uah_trial/release.py ../uah_trial/calibration.py '
                  '../uah_trial/convert.py ../uah_trial/survey.py ../uah_trial/development.py')


def check(hd, quality, n):
    if (hd.shape != (n,) or quality.shape != (n,) or not np.iscomplexobj(hd)
            or not np.isrealobj(quality) or not np.isfinite(hd).all()
            or not np.isfinite(quality).all() or np.any((quality < 0.) | (quality > 1.))
            or np.any(abs(abs(hd) - (quality > 0.)) > 1.e-10)):
        raise ValueError('Invalid bearing data')
    return hd, quality


def extract(sensor, t):
    """Return direction in East+i*North and geometric quality, before mounting offset."""
    if not isinstance(sensor, bytes) or re.search(rb'^POSI;', sensor, re.M):
        raise ValueError('Sensor-only bytes required')
    t = np.asarray(t, float)
    if (t.ndim != 1 or not np.isfinite(t).all()
            or not np.allclose(np.diff(t), .5, atol=1.e-7, rtol=0.)):
        raise ValueError('Expected half-second clock')
    if not len(t):
        return np.zeros(0, complex), np.zeros(0)
    gravity, live = _sample(_read(sensor, b'ACCE', (0, 2, 3, 4)), t, .16)
    field_3d, have = _sample(_read(sensor, b'MAGN', (0, 2, 3, 4)), t, .25)
    length = np.linalg.norm(gravity, axis=1)
    up = gravity / length.clip(.01)[:, None]
    raw = np.linalg.norm(field_3d, axis=1)
    have &= (raw > 3.) & (raw < 300.)
    # The two half-second means are centred near t-.25. _turns already
    # subtracts .12 for its original shorter magnetometer window.
    rot, turned = magnetic._turns(sensor, t-.13)
    update = turned & have & np.r_[False, have[:-1]]
    corrected = magnetic._correct(field_3d, rot, update)
    east = np.cross(corrected, up)
    horizontal = np.linalg.norm(east, axis=1)
    east /= horizontal.clip(.01)[:, None]
    # Project the top (phone +Y) onto the estimated east and north axes.
    top = east[:, 1] + 1j*np.cross(up, east)[:, 1]
    good = live & have & (length > 5.) & (length < 16.) & (horizontal > 1.) & (abs(top) > .2)
    hd = np.where(good, top / abs(top).clip(.01), 0j)
    quality = np.where(good, abs(top).clip(0., 1.) * (horizontal/15.).clip(0., 1.)
                       / (1. + ((length-9.81)/2.)**2) * np.where(turned, 1., .5), 0.)
    return check(hd, quality, len(t))


def phase(angles):
    """Robust circular centre in radians, including offsets spanning the branch cut."""
    x = np.asarray(angles, float)
    if x.ndim != 1 or len(x) < 12 or not np.isfinite(x).all():
        raise ValueError('Expected 12 or more valid training chords')
    centre = np.exp(1j*x).mean()
    if abs(centre) < .1:
        raise ValueError('Ambiguous heading')
    theta = np.angle(centre)
    return float(np.angle(np.exp(1j*(theta + np.median(np.angle(np.exp(1j*(x-theta))))))))


def displacement(v, k):
    return np.diff(np.r_[0j, np.cumsum(v)][k])


def training(i, signal):
    if i not in sv.ALL:
        raise ValueError('Training recordings only')
    hd, _, t = signal
    a = development.load(i, development.ready())
    np.testing.assert_array_equal(t, a['t'])
    y = a['reference']
    k = t.searchsorted(y[:, 0], side='right')
    east, north = xy(y, a['origin']).T
    actual = np.diff(east+1j*north)
    # No cross-fitted heading, pressure-derived floor height or radio
    # estimates in training. Use the uncalibrated speed for each phone.
    v = calibration.load(i)['v']
    estimate = displacement(abs(v)*hd, k)
    dt = np.diff(y[:, 0])
    same = np.diff(y[:, 3]) == 0
    keep = same & (abs(actual) >= 6.) & (abs(estimate) >= 3.) & (dt > 0.) & (dt <= 45.)
    fit = np.angle(actual[keep]/estimate[keep])
    evaluation = same & (dt > 4.) & (abs(actual) > 5.)
    return fit, (actual[evaluation], k, evaluation)


def fit(samples, omit):
    keep, test = sv.split(omit)
    if any(p[0] == q[0] for p in keep for q in test):
        raise ValueError('Both phones must stay together')
    values = np.concatenate([samples[i][0] for i in keep])
    offset = phase(values)
    return dict(routes=sorted({i[0] for i in keep}), chords=len(values), radians=offset,
                degrees=round(float(np.rad2deg(offset)), 5))


def stats(reference, pred):
    error = abs(pred-reference)
    valid = abs(pred) > 1.e-6
    yaw = abs(np.angle(pred[valid]/reference[valid], deg=True))
    return dict(n=len(reference), directions=len(yaw), yaw_median_deg=round(float(np.median(yaw)), 4),
                yaw_p90_deg=round(float(np.percentile(yaw, 90)), 4),
                median_m=round(float(np.median(error)), 4),
                p90_m=round(float(np.percentile(error, 90)), 4),
                within3=int(sum(error <= 3.)), within5=int(sum(error <= 5.)))


def diagnostic(records, samples, folds):
    rows = []
    for i in sv.ALL:
        hd, _, t = records[i]
        a = field.load(i)
        np.testing.assert_array_equal(t, a['t'])
        truth, k, take = samples[i][1]
        speed = abs(a['heading'])*(1.-.58*a['rise'])
        calibrated = hd*np.exp(1j*folds[str(i[0])]['radians'])
        methods = dict(heading=a['heading'], velocity=a['velocity'], corrected=speed*hd,
                       calibrated=speed*calibrated)
        rows.append((truth, {name:displacement(v, k)[take] for name, v in methods.items()}))
    y = np.concatenate([r[0] for r in rows])
    return {name:stats(y, np.concatenate([r[1][name] for r in rows])) for name in rows[0][1]}


def path(i):
    return LOCAL/('bearing-'+cache.name(i))


def worker(i):
    # cache.sensor reads only the measurement stream for regression. The
    # field16 clock comes from the previous sensor-only replay cache.
    with threadpool_limits(limits=1), sv.data() as archive:
        t = field.load(i)['t']
        blob = cache.sensor(archive, i)
        start = perf_counter()
        hd, quality = extract(blob, t)
        seconds = perf_counter()-start
        cut = len(t)//2
        prefix = b'\n'.join(row for row in blob.splitlines()
                             if float(row.split(b';', 2)[1]) <= t[cut-1])
        for small, full in zip(extract(prefix, t[:cut]), (hd, quality), strict=True):
            np.testing.assert_allclose(small, full[:cut], atol=1.e-10, rtol=0.)
        print('Bearing', i, len(t), 'ticks', round(seconds, 3), 'seconds', flush=True)
        return (hd, quality, t), seconds


def load(i):
    """Return calibrated ENU unit headings and quality on the existing 2 Hz clock."""
    file = path(i)
    meta = sv.train.jsonfile(MANIFEST)
    report = sv.train.jsonfile(REPORT)
    omit = i[0] if i in sv.ALL else None
    params = report['folds'][str(omit)]
    if (meta['report'] != sv.train.digest(REPORT) or report['source'] != source()
            or params['routes'] != [r for r in sv.ROUTES if r != omit]
            or meta['files'][file.name] != sv.train.digest(file)):
        raise ValueError('Rebuild bearing cache')
    with np.load(file, allow_pickle=False) as cached:
        t = field.load(i)['t']
        np.testing.assert_array_equal(t, cached['t'])
        return check(cached['hd']*np.exp(1j*params['radians']), cached['quality'], len(t))


def main():
    sv.private(LOCAL)
    src = source()
    ids = sv.ALL+cache.REG
    with ProcessPoolExecutor(max_workers=3) as pool:
        output = dict(zip(ids, pool.map(worker, ids), strict=True))
    records = {i:row[0] for i, row in output.items()}
    samples = {i:training(i, records[i]) for i in sv.ALL}
    folds = {str(r):fit(samples, r) for r in sv.ROUTES+(None,)}
    diag = diagnostic(records, samples, folds)
    groups = {}
    files = {}
    for group, which in (('development', sv.ALL), ('regression', cache.REG)):
        count = missing = prefix = 0
        for i in which:
            hd, quality, t = records[i]
            file = path(i)
            np.savez(file, hd=hd, quality=quality, t=t)
            files[file.name] = sv.train.digest(file)
            count += len(t)
            missing += int(sum(quality == 0.))
            prefix += len(t)//2
        groups[group] = dict(logs=len(which), ticks=count, missing=missing, prefix=prefix)
    if source() != src:
        raise ValueError('Bearing source changed during extraction')
    sv.train.dump(REPORT, dict(source=src, groups=groups, folds=folds, diagnostic=diag))
    seconds = [row[1] for row in output.values()]
    total = sum(row['ticks'] for row in groups.values())
    ms = round(1000*sum(seconds)/total, 4)
    sv.train.dump(MANIFEST, dict(report=sv.train.digest(REPORT), files=files,
                                ms_per_tick=ms, seconds=seconds))
    for i in ids:
        load(i)
    print(groups, diag, 'amortized extraction ms/tick', ms, flush=True)


if __name__ == '__main__':
    main()
