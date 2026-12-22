"""Private magnetic profiles from the five IPIN Track 3 training partitions.

Only measured POSI records are survey labels. Coordinates associated with
profiles between them are offline estimates, never extra measured fixes.
The same year's query and bank share an origin. Their two roles are for
disjoint training folds, not permission to match a walk against itself.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import re

import numpy as np
from threadpoolctl import threadpool_limits

from field16 import magnetic, model, sequence
from signal_match import extract
from signal_sequence import prepare
from tracking.source import parse
from uah_trial import odometry, survey as sv


HERE = Path(__file__).resolve().parent
LOCAL = sv.LOCAL / 'match_guard'
N = {'2018': 22, '2019': 50, '2020': 78, '2022': 89, '2025': 72}
YEARS = tuple(N)
SENSOR = re.compile(rb'^(?:ACCE|GYRO|MAGN|AHRS);[^\r\n]*', re.M)
MARK = re.compile(rb'^POSI;[^\r\n]*', re.M)


def version():
    files = ('sources.py', '../field16/model.py', '../field16/sequence.py',
             '../field16/survey.py', '../field16/magnetic.py', '../uah_trial/odometry.py',
             '../signal_match/extract.py', '../signal_sequence/prepare.py',
             '../tracking/source.py', '../tracking/train.py', '../tracking/motion.py')
    return {name: sv.train.digest(HERE / name) for name in files}


def _file(year, i):
    if year not in N or type(i) is not int or i not in range(N[year]):
        raise ValueError('Expected a training stream')
    return LOCAL / f'{year}-train-{i:03}.npz'


def _pack(ref, prefix):
    d = {k: getattr(ref.trail, k) for k in ('tick', 'mag', 'line', 'q')}
    d.update(z=ref.z, floor=ref.floor)
    if any(len(a) != len(ref.z) or not np.isfinite(a).all() for a in d.values()):
        raise ValueError('Invalid reference values')
    return {prefix+k: a for k, a in d.items()}


def _read(f, prefix):
    trail = sequence.Trail(*(f[prefix+k] for k in ('tick', 'mag', 'line', 'q')))
    return model.Reference(trail, f[prefix+'z'], f[prefix+'floor'])


def _valid_rows(sensor):
    # Some published recordings end halfway through a sensor record. Mirror
    # the source parser's skip-invalid policy for exactly the columns used.
    rows = []
    skipped = 0
    for raw in sensor.splitlines():
        a = raw.rstrip(b';').split(b';')
        cols = ((1, 6, 7, 8) if a[0] == b'AHRS' else
                (1, 2, 3, 4, 5) if a[0] == b'GYRO' else (1, 3, 4, 5))
        try:
            for j in cols:
                float(a[j])
        except (IndexError, ValueError):
            skipped += 1
            continue
        rows.append(raw)
    return b'\n'.join(rows), skipped


def _profiles(blob, w, origin):
    # App receipt times determine availability. Keep the second (hardware)
    # timestamp in each raw gyro record to integrate batched callbacks.
    marks = w['mark']
    raw = MARK.findall(blob)
    expected = parse(b'\n'.join(raw))['POSI']
    np.testing.assert_array_equal(marks, expected)
    t, old = w['t'], w['v']
    if (len(marks) < 2 or len(raw) != len(marks) or not len(t)
            or abs(marks[0, 0]+.5-t[0]) > 1.e-7 or marks[-1, 0] > t[-1]+1.e-7
            or (abs(marks[:, 1:3]) > [90., 180.]).any()):
        raise ValueError('Unusable training marker or clock')
    sensor = b'\n'.join(SENSOR.findall(blob))
    skipped = 0
    try:
        field = magnetic.channels(sensor, t)
        motion = odometry.motion(sensor, t, old)
    except ValueError:
        sensor, skipped = _valid_rows(sensor)
        if not skipped:
            raise
        field = magnetic.channels(sensor, t)
        motion = odometry.motion(sensor, t, old)
    turn = motion['turn']
    relative = abs(motion['v'])*np.exp(1j*(turn.cumsum()-.5*turn))
    data = dict(t=t, field=field, relative=relative, heading=motion['v'],
                quality=motion['quality'])
    query, bank = model.index(data, marks, origin)
    valid = np.isfinite(field).all(1)
    counts = dict(walks=1, markers=len(marks), post_launch=len(marks)-1, bad_sensor_rows=skipped,
                  magnetic_walks=int(valid.any()), ticks=len(t), magnetic=int(valid.sum()),
                  query=len(query.z), bank=len(bank.z), query_walks=int(bool(len(query.z))),
                  bank_walks=int(bool(len(bank.z))))
    return _pack(query, 'q_') | _pack(bank, 'b_'), counts


def _site(year, files):
    if year not in N:
        raise ValueError('Unknown training year')
    counts = Counter()
    entries = {}
    with threadpool_limits(limits=1):
        for i, blob in extract.records(year, 'train'):
            path = _file(year, i)
            if i != len(entries):
                raise ValueError('Unexpected training order')
            job = year, 'train', i
            w = prepare.load(job, files)
            if i == 0:
                origin = w['mark'][0, 1:3].copy()
            data, stats = _profiles(blob, w, origin)
            temp = path.with_suffix('.part')
            with temp.open('wb') as out:
                np.savez(out, **data)
            temp.replace(path)
            entries[path.name] = dict(output=sv.train.digest(path),
                                      motion=files[prepare.path(job).name],
                                      source=hashlib.sha256(blob).hexdigest())
            counts.update(stats)
            if (i+1) % 10 == 0 or i+1 == N[year]:
                print(year, i+1, '/', N[year], dict(counts), flush=True)
    if len(entries) != N[year]:
        raise ValueError('Missing training stream')
    return year, dict(counts), entries


def _manifest():
    meta = sv.train.jsonfile(LOCAL / 'inputs.json')
    names = {_file(yr, i).name for yr in YEARS for i in range(N[yr])}
    if (meta['version'] != version() or set(meta['files']) != names
            or {yr: r['walks'] for yr, r in meta['counts'].items()} != N):
        raise ValueError('Rebuild private training profiles')
    return meta


def ready():
    """Only code hashes and site aggregates can leave the private directory."""
    meta = _manifest()
    return {key: meta[key] for key in ('version', 'counts')}


def load(year):
    if year not in N:
        raise ValueError('Unknown training year')
    entries = _manifest()['files']
    result = {}
    for i in range(N[year]):
        path = _file(year, i)
        if sv.train.digest(path) != entries[path.name]['output']:
            raise ValueError('Changed training profile')
        with np.load(path, allow_pickle=False) as f:
            result[i] = _read(f, 'q_'), _read(f, 'b_')
    return result


def main():
    sv.private(LOCAL)
    src = version()
    if prepare.N != N or not (extract.ipin2018.ROOT / (extract.ipin2018.PACKAGE+'.zip')).is_file():
        raise ValueError('Expected the existing five training archives')
    files = prepare.ready()
    counts, entries = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = []
        for yr in ('2019', '2022', '2020', '2025', '2018'):
            subset = {prepare.path((yr, 'train', i)).name for i in range(N[yr])}
            jobs.append(pool.submit(_site, yr, {k: files[k] for k in subset}))
        for job in as_completed(jobs):
            year, stats, items = job.result()
            counts[year] = stats
            entries.update(items)
    if src != version() or len(entries) != sum(N.values()):
        raise ValueError('Training code or source partitions changed')
    temp = LOCAL / 'inputs.part'
    sv.train.dump(temp, dict(version=src, counts={y: counts[y] for y in YEARS}, files=entries))
    temp.replace(LOCAL / 'inputs.json')
    ready()


if __name__ == '__main__':
    main()
