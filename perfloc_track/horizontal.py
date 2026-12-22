"""Causal horizontal control on the six NIST Four Phones development walks.

The IPIN 2025 speed network is frozen. Assume the Android screen top (device
+y) points along travel, even for arm-mounted phones, unusual gaits and carts.
Use magnetic north directly as grid north. No declination, mounting correction,
survey-based yaw initialization, floor, map, or knowledge of the scenario.
"""
import hashlib
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tracking import motion
from . import marks, raw

HERE = Path(__file__).resolve().parent
MODEL = raw.ROOT / 'models/ipin2025/speed.npz'
WEIGHTS = '0202bd198a067bcbfb4b2892140f92a136e3c1c67b717b6a491052aaeb3ec3fc'


def version():
    names = ('perfloc_track/horizontal.py', 'perfloc_track/marks.py', 'tracking/motion.py')
    return raw.version() | {n: hashlib.sha256((raw.ROOT / n).read_bytes().replace(
        b'\r\n', b'\n')).hexdigest() for n in names} | {'models/ipin2025/speed.npz': raw.digest(MODEL)}


@lru_cache(maxsize=1)
def _network():
    if raw.digest(MODEL) != WEIGHTS:
        raise ValueError('Changed IPIN 2025 speed network')
    with np.load(MODEL, allow_pickle=False) as data:
        return dict(data)


def _direction(ahrs, t):
    # raw.convert has already flipped xyz when the quaternion scalar was
    # negative. Project the second rotation matrix column into east/north.
    grid = t[:, None] - np.arange(motion.N - 1, -1, -1)[None, :] / motion.HZ
    vec, fresh = motion.at(ahrs, grid, .16)
    x, y, z = vec.transpose(2, 0, 1)
    norm2 = x*x + y*y + z*z
    w = np.sqrt(np.maximum(0., 1. - norm2))
    top = 2.*(x*y - w*z) + 1j*(1. - 2.*(x*x + z*z))
    usable = fresh & (norm2 <= 1.003)
    mean = np.where(usable, top, 0j).mean(1)
    ok = (usable.mean(1) > .7) & (abs(mean) > 1.e-6)
    return mean / abs(mean).clip(1.e-6), ok


def predict(channels, launch_s):
    """Absolute receipt/launch seconds in, elapsed 0.5 s ticks and relative EN metres out.

    A missing interval produces no displayed position for that tick and no
    displacement. Subsequent valid intervals resume without backfilling a gap.
    """
    if not np.isfinite(launch_s):
        raise ValueError('Invalid launch time')
    inputs = {}
    for key in ('ACCE', 'GYRO', 'PRES', 'AHRS'):
        a = np.asarray(channels[key], dtype=float)
        if (a.ndim != 2 or a.shape[1] != (2 if key == 'PRES' else 4)
                or not np.isfinite(a).all() or (np.diff(a[:, 0]) < 0.).any()):
            raise ValueError('Malformed receipt stream')
        inputs[key] = a
    end = max((a[-1, 0] for a in inputs.values() if len(a)), default=launch_s)
    if end - launch_s < motion.DT:
        return np.empty(0), np.empty((0, 2))
    obs = motion.encode(inputs, launch_s)
    speed = motion.predict(obs, _network())
    direction, visible = _direction(inputs['AHRS'], obs['t'])
    good = obs['valid'] & visible & np.isfinite(speed)
    path = np.cumsum(np.where(good, direction * speed * motion.DT, 0j))
    xy = np.column_stack((path.real, path.imag))
    xy[~good] = np.nan
    return obs['t'] - launch_s, xy


def _counts(distance):
    return dict(references=len(distance), pass3=int((distance <= 3.).sum()),
                pass5=int((distance <= 5.).sum()), missing=int((~np.isfinite(distance)).sum()))


def score(t, xy, labels, normal):
    """Each measured dot after launch, including repeats and missing estimates."""
    if (xy.shape != (len(t), 2) or normal.shape != (len(labels),) or normal[0]
            or np.any(np.diff(t) <= 0.) or np.any(np.diff(labels[:, 0]) <= 0.)):
        raise ValueError('Invalid scoring inputs')
    elapsed = labels[1:, 0] - labels[0, 0]
    position = labels[1:, 1:3] - labels[0, 1:3]
    index = t.searchsorted(elapsed, side='right') - 1
    active = index >= 0
    active[active] &= elapsed[active] <= t[index[active]] + .501
    predicted = np.full_like(position, np.nan, dtype=float)
    predicted[active] = xy[index[active]]
    distance = dict(zero=np.linalg.norm(position, axis=1),
                    ipin=np.linalg.norm(position - predicted, axis=1))
    return {name: {key: _counts(err[mask]) for key, err in distance.items()}
            for name, mask in [('all', slice(None)), ('normal', normal[1:])]}


def _aggregate(rows):
    return {group: {key: {k: sum(r[group][key][k] for r in rows)
                         for k in ('references', 'pass3', 'pass5', 'missing')}
                    for key in ('zero', 'ipin')} for group in ('all', 'normal')}


def evaluate():
    src = version()
    manifest = raw.ready()
    if src['models/ipin2025/speed.npz'] != WEIGHTS or manifest['source'] != raw.version():
        raise ValueError('Unexpected control or data source')
    # Complete all displays and raw-prefix checks before reading any later
    # checkpoint, maneuver annotation or normal-walking mask.
    forecasts = {}
    for task in marks.TASKS:
        for device in marks.DEVICES:
            channels = raw.load(task, device)
            launch = marks.start(task, device)[0]
            t, xy = predict(channels, launch)
            cutoff = launch + t[len(t)//2]
            prefix = {k: a[a[:, 0] <= cutoff] for k, a in channels.items()}
            short, pos = predict(prefix, launch)
            if not len(short) or len(short) >= len(t):
                raise ValueError('Invalid prefix test')
            np.testing.assert_array_equal(short, t[:len(short)])
            np.testing.assert_allclose(pos, xy[:len(short)], atol=1.e-7, rtol=0., equal_nan=True)
            forecasts[task, device] = launch, t, xy
    tasks = {}
    for task in marks.TASKS:
        normal = marks.normal(task)
        records = {}
        for device in marks.DEVICES:
            launch, t, xy = forecasts[task, device]
            y = marks.labels(task, device)
            if y[0, 0] != launch:
                raise ValueError('Changed launch')
            records[device] = score(t, xy, y, normal)
        tasks[task] = dict(devices=records, **_aggregate(list(records.values())))
    devices = {d: _aggregate([r['devices'][d] for r in tasks.values()]) for d in marks.DEVICES}
    if len(forecasts) != 24 or src != version() or manifest != raw.ready():
        raise ValueError('Incomplete or changed experiment')
    # Four devices observed the same six walks simultaneously. Totals count
    # device-marker comparisons, not independent walks or distinct locations.
    return dict(source=src, walks=len(tasks), prefix_checks=len(forecasts),
                tasks=tasks, devices=devices, **_aggregate(list(devices.values())))


def main():
    with threadpool_limits(limits=1):
        result = evaluate()
    (HERE / 'horizontal.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n',
                                         encoding='utf8', newline='\n')
    for group in ('all', 'normal'):
        print(group, result[group])


if __name__ == '__main__':
    main()
