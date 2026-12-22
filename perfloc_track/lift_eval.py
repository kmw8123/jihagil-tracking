"""AICOS-HAR v1.0.1, fixed project validation participants only.

Each activity/trial is presegmented. ElevatorUp/Down indicate the direction
of that recording, without independent stop counts or event times. A strict
hit requires one report with that direction. Multiple reports are not assumed
to be independently labelled stops. No pressure channel enters this replay.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from vertical_modes import prepare as source
from . import lift

HERE = Path(__file__).resolve().parent
CACHE = source.CACHE / 'validation.npz'
SPLIT = source.DISC.parent / 'split-manifest.json'
VALIDATION = '0c28f38db37a1df41d04b45b604cfb5c45dae38841b56f370c248c0fdc25367a'
DIRECTION = {'ElevatorUp': 1, 'ElevatorDown': -1}
ACTIVITIES = {'ElevatorUp': 61, 'ElevatorDown': 64, 'Walking': 249, 'Running': 41,
              'Upstairs': 160, 'Downstairs': 161, 'RampUp': 48, 'RampDown': 46,
              'Sitting': 48, 'Standing': 44, 'LyingDown': 21}


def version():
    files = ('vertical_modes/prepare.py', 'perfloc_track/lift.py', 'perfloc_track/lift_eval.py')
    hashes = {key: hashlib.sha256((source.ROOT / key).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for key in files}
    return dict(hashes, archive=source.OFFICIAL, validation=source.sha(CACHE),
                split_manifest=source.sha(SPLIT))


def roster():
    # The archived project split supplies just the participant assignment.
    # Read only the validation index and labels, never its precomputed features.
    meta = json.loads(SPLIT.read_text('utf8'))
    partition = meta['participant_to_split']
    order = sorted(partition, key=lambda s: hashlib.sha256((source.SEED + '|' + s).encode()).hexdigest())
    people = {s for s, part in partition.items() if part == 'validation'}
    if (meta['seed'] != source.SEED or len(order) != 106 or people != set(order[64:85])
            or source.sha(CACHE) != VALIDATION):
        raise ValueError('Different validation split')
    with np.load(CACHE, allow_pickle=False) as f:
        subjects, trials, codes = f['subject'], f['activity'], f['y']
    records = {}
    for person, trial, code in zip(subjects, trials, codes, strict=True):
        name = str(trial).split('_')[0]
        if (person not in people or name not in ACTIVITIES or source.CODES.get(name, 0) != code
                or (person, trial) in records):
            raise ValueError('Unexpected validation acquisition')
        records[str(person), str(trial)] = name
    if (set(subjects) != people or Counter(records.values()) != ACTIVITIES or
            (source.LABELS[source.CODES['ElevatorUp']], source.LABELS[source.CODES['ElevatorDown']])
            != ('elevator_up', 'elevator_down')):
        raise ValueError('Changed labels or coverage')
    return records


def phones(z, records):
    # Same single smartphone per subject/trial as vertical_modes.prepare.aicos.
    # Availability is from the directory only. No barometer contents are read.
    candidates = defaultdict(list)
    for name in z.namelist():
        if not name.endswith('/Accelerometer.txt'):
            continue
        root, person, trial, device, _ = name.split('/')
        if root != 'AICOS-HAR' or (person, trial) not in records:
            continue
        token = device.split('_')[0]
        if token.startswith('W') and token[1:].isdigit():
            continue
        base = name.rsplit('/', 1)[0]
        candidates[person, trial].append((base + '/Barometer.txt' in z.NameToInfo,
                                          base + '/Gyroscope.txt' in z.NameToInfo, base))
    if set(candidates) != set(records):
        raise ValueError('Missing validation smartphone')
    for key, activity in records.items():
        yield activity, max(candidates[key])[2]


def observe(z, base):
    # Timestamp in ns, acceleration in m/s², angular rate in rad/s per the
    # release README. read_sensor already converts timestamps to seconds.
    acc = source.read_sensor(z, base + '/Accelerometer.txt', 4)
    gyro = source.read_sensor(z, base + '/Gyroscope.txt', 4)
    if not len(acc):
        raise ValueError('Empty acceleration recording')
    t0 = acc[0, 0]
    for sensor in (acc, gyro):
        sensor[:, 0] -= t0
    disjoint = bool(len(gyro) and (gyro[-1, 0] < 0. or gyro[0, 0] > acc[-1, 0]))
    # Never shift an unrelated interval into the accelerometer clock. A
    # recording with no concurrent gyro is still evaluated on acceleration.
    return acc, gyro[:0] if disjoint else gyro, disjoint


def grade(events, expected, end):
    if (events.ndim != 2 or events.shape[1] != 2 or not np.isfinite(events).all()
            or not np.isin(events[:, 1], (-1, 1)).all() or np.any(np.diff(events[:, 0]) < 0.)
            or np.any(events[:, 0] < 0.) or np.any(events[:, 0] > end + 1.e-7)):
        raise ValueError('Invalid detector reports')
    n = len(events)
    up = int((events[:, 1] > 0).sum())
    down = n - up
    # Mutually exclusive record outcomes, plus counts of every emitted report.
    counts = dict(records=1, no_event=int(n == 0), single_up=int(up == n == 1),
                  single_down=int(down == n == 1), duplicate_up=int(up == n and n > 1),
                  duplicate_down=int(down == n and n > 1), mixed=int(up > 0 and down > 0),
                  with_event=int(n > 0), reports=n, up_reports=up, down_reports=down,
                  extra_reports=max(n - 1, 0))
    if expected:
        right = up if expected == 1 else down
        counts.update(exact=int(right == n == 1), opposite_single=int(n == 1 and not right),
                      any_correct=int(right > 0), only_correct=int(right == n and n > 0),
                      correct_reports=right, opposite_reports=n-right)
    else:
        counts.update(false_alarm_records=int(n > 0), false_reports=n)
    return counts


def _batch(records):
    out = []
    with ZipFile(source.ARCHIVE) as z:
        for name, base in records:
            acc, gyro, disjoint = observe(z, base)
            events = lift.detect(acc, gyro)
            counts = grade(events, DIRECTION.get(name, 0), acc[-1, 0])
            counts['with_gyro'] = int(bool(len(gyro)))
            counts['disjoint_gyro'] = int(disjoint)
            out.append((name, counts))
    return out


def run():
    sig = version()
    if source.sha(source.ARCHIVE) != source.OFFICIAL:
        raise ValueError('Unrecognized AICOS-HAR release')
    records = roster()
    by_activity = defaultdict(Counter)
    totals = {'elevator': Counter(), 'other': Counter()}
    with ZipFile(source.ARCHIVE) as z:
        readme = z.read('AICOS-HAR/README.txt').decode('utf8')
        if not all(k in readme for k in ('meters per second squared', 'radians per second',
                                         'Timestamp: nanosecond')):
            raise ValueError('Unverified measurement units')
        jobs = list(phones(z, records))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(_batch, [jobs[j::4] for j in range(4)]):
            for name, counts in batch:
                by_activity[name].update(counts)
                totals['elevator' if name in DIRECTION else 'other'].update(counts)
    for key, counts in [*by_activity.items(), *totals.items()]:
        outcomes = ('no_event', 'single_up', 'single_down', 'duplicate_up', 'duplicate_down', 'mixed')
        if (counts['records'] != (ACTIVITIES | {'elevator': 125, 'other': 818})[key]
                or sum(counts[k] for k in outcomes) != counts['records']
                or counts['with_event'] + counts['extra_reports'] != counts['reports']):
            raise ValueError('Incomplete validation')
    if sig != version():
        raise ValueError('Scoring source changed during replay')
    return dict(source=sig, participants=len({p for p, _ in records}), records=len(records),
                activities=dict(sorted(by_activity.items())), **totals)


if __name__ == '__main__':
    result = run()
    source.write(HERE / 'lift_validation.json', result)
    print('elevator', dict(result['elevator']))
    print('other', dict(result['other']))
