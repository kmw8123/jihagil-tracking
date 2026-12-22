"""Frozen regression on AICOS participants not used in detector development."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from zipfile import ZipFile

import numpy as np
from . import coast, lift, lift_eval as a

LOCK = a.HERE/'lift_lock.json'
FINAL = a.source.CACHE/'final.npz'
EXPECTED = 'df0e7ae721c2d584dfd9e0dacb7f47dc03a52dfe6a592d5abd0a2637e9ac1915'


def version():
    src = a.version()
    if a.source.sha(FINAL) != EXPECTED:
        raise ValueError('Changed regression split')
    for name in ('HOLDOUT.md', 'lift_holdout.py', 'coast.py', 'coast_eval.py', 'coast.json',
                 'lift_validation.json', 'lift_replay.json'):
        src['perfloc_track/'+name] = hashlib.sha256(
            (a.HERE/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return dict(source=src, regression=EXPECTED)


def roster():
    groups = json.loads(a.SPLIT.read_text('utf8'))['participant_to_split']
    order = sorted(groups, key=lambda s: hashlib.sha256((a.source.SEED+'|'+s).encode()).hexdigest())
    people = {p for p in groups if groups[p] == 'final'}
    if people != set(order[85:]) or len(people) != 21 or people.intersection(p for p, _ in a.roster()):
        raise ValueError('Participant overlap')
    records = {}
    with np.load(FINAL, allow_pickle=False) as f:
        for person, trial, y in zip(f['subject'], f['activity'], f['y'], strict=True):
            key = str(person), str(trial)
            name = key[1].split('_')[0]
            if key[0] not in people or key in records or y != a.source.CODES.get(name, 0):
                raise ValueError('Incorrect acquisition')
            records[key] = name
    counts = Counter(records.values())
    if (len(records), counts['ElevatorUp'], counts['ElevatorDown']) != (1208, 73, 74):
        raise ValueError('Unrecognized split')
    return records


def batch(items):
    out = []
    with ZipFile(a.source.ARCHIVE) as z:
        for name, base in items:
            acc, gyro, disjoint = a.observe(z, base)
            results = [fn(acc, gyro) for fn in (lift.detect, coast.detect)]
            target = a.DIRECTION.get(name, 0)
            rows = [a.grade(x, target, acc[-1, 0]) for x in results]
            field = 'only_correct' if target else 'false_alarm_records'
            before, after = [r[field] for r in rows]
            pair = dict(new=int(after and not before), removed=int(before and not after),
                        disjoint=int(disjoint), gyro=int(bool(len(gyro))))
            out.append((name, *rows, pair))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    args = cli.parse_args()
    src = version()
    if args.freeze:
        with LOCK.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(src, indent=2, allow_nan=False)+'\n')
        return
    if json.loads(LOCK.read_text('utf8')) != src or a.source.sha(a.source.ARCHIVE) != a.source.OFFICIAL:
        raise ValueError('Check locked versions')
    with ZipFile(a.source.ARCHIVE) as z:
        jobs = list(a.phones(z, roster()))
    rows = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for items in pool.map(batch, [jobs[j::4] for j in range(4)]):
            for name, old, new, pair in items:
                for key in (name, 'elevator' if name in a.DIRECTION else 'other'):
                    d = rows.setdefault(key, dict(first=Counter(), coast=Counter(), paired=Counter()))
                    d['first'].update(old)
                    d['coast'].update(new)
                    d['paired'].update(pair)
    if version() != src:
        raise ValueError('Changed inputs')
    for key in ('elevator','other'):
        print(key, rows[key], flush=True)
    a.source.write(a.HERE/'lift_holdout.json', dict(lock=src, groups=rows))


if __name__ == '__main__':
    main()
