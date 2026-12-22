"""No model imports. Verify all sealed displays before opening reference trajectories."""
from collections import defaultdict
import json
import numpy as np
from . import forecast, guard, grade, layout


def score(row, y, compare=None):
    if compare is not None:
        for field in ('t', 'origin', 'start', 'site', 'gyro', 'pressure', 'gnss'):
            if not np.array_equal(row[field], compare[field]):
                raise ValueError('Incompatible comparator clocks or input')
    return grade.compute(row['t'], row['base'] if compare is None else compare['view'],
                         row['view'], row['origin'], row['start'], y, row['gnss'],
                         row['site'].item(), row['gyro'].item(), row['pressure'].item())


def main():
    out = guard.verify()
    dest = guard.HERE/'scores.json'
    if dest.exists():
        raise ValueError('Already scored')
    sealed = out/'sealed.json'
    lock = json.loads(sealed.read_text('utf8'))
    if forecast.sealed(out) != {k: lock[k] for k in ('protocol', 'forecasts')}:
        raise ValueError('Forecasts not sealed')
    groups = defaultdict(list)
    skipped = defaultdict(int)
    for year, release in layout.PACKAGES.items():
        with release.archive() as z:
            for i, _, gt in layout.files(year, z):
                with z.open(gt) as f:
                    y = np.stack(list(layout.markers(f)))
                displays = {}
                for arm in layout.ARMS[year]:
                    with np.load(out/f'{year}-{i:02d}-{arm}.npz', allow_pickle=False) as a:
                        row = displays[arm] = dict(a)
                    skipped[arm] += int(row['unsupported'])
                    groups[arm].append(score(row, y))
                if year == '2018':
                    groups['seoul_effect'].append(score(displays['research'], y, displays['no_seoul']))
    report = dict(protocol=lock['protocol'], frozen_commit=lock['commit'],
                  sealed_sha256=guard.fingerprint(sealed), sealed_utc=lock['utc'],
                  unsupported_walks=skipped, results={k: grade.summarize(v) for k,v in groups.items()})
    guard.write(dest, report)
    for k, r in report['results'].items():
        print(k, r['walks'], r['scores']['after'], r['paired'], flush=True)


if __name__ == '__main__':
    main()
