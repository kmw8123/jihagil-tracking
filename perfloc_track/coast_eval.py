"""Compare complete independent reports from the coast and steady-start detectors."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from zipfile import ZipFile

import numpy as np
from . import coast, lift_eval as a, lift_replay as b, marks, raw


def version():
    sig = b.version()
    sig.update({k: hashlib.sha256((raw.ROOT/k).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                for k in ('perfloc_track/coast.py', 'perfloc_track/coast_eval.py',
                          'perfloc_track/lift_eval.py', 'perfloc_track/lift_replay.json',
                          'perfloc_track/lift_validation.json')})
    return sig


def batch(items):
    out = []
    with ZipFile(a.source.ARCHIVE) as z:
        for name, base in items:
            acc, gyro, disjoint = a.observe(z, base)
            events = coast.detect(acc, gyro)
            counts = a.grade(events, a.DIRECTION.get(name, 0), acc[-1, 0])
            counts.update(with_gyro=int(bool(len(gyro))), disjoint_gyro=int(disjoint))
            if name in a.DIRECTION:
                first = a.lift.detect(acc, gyro)
                emitted = int(len(first) > 0)
                counts.update(previous=emitted, gained=int(not emitted and len(events)>0),
                              lost=int(emitted and not len(events)))
                t = acc[len(acc)//2, 0]
                early = coast.detect(acc[acc[:, 0] <= t], gyro[gyro[:, 0] <= t])
                np.testing.assert_array_equal(early, events[events[:, 0] <= t])
            out.append((name, counts))
    return out


def other():
    previous = json.loads((a.HERE/'lift_validation.json').read_text('utf8'))
    if a.version() != previous['source'] or a.source.sha(a.source.ARCHIVE) != a.source.OFFICIAL:
        raise ValueError('Changed AICOS validation set')
    with ZipFile(a.source.ARCHIVE) as z:
        jobs = list(a.phones(z, a.roster()))
    rows = {k: Counter() for k in a.ACTIVITIES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for results in pool.map(batch, [jobs[i::4] for i in range(4)]):
            for name, values in results:
                rows[name].update(values)
    if any(v['records'] != a.ACTIVITIES[k] for k, v in rows.items()):
        raise ValueError('Incomplete validation')
    for name in a.DIRECTION:
        if rows[name]['previous'] != previous['activities'][name]['with_event']:
            raise ValueError('Earlier results do not reproduce')
    totals = {}
    for group, required in [('elevator', True), ('other', False)]:
        r = Counter()
        for k, d in rows.items():
            if (k in a.DIRECTION) == required:
                r.update(d)
        totals[group] = r
        print(group, dict(r), flush=True)
    return dict(activities=rows, **totals)


def nist():
    raw.ready()
    forecasts = {}
    for task in raw.TASKS:
        for device in raw.DEVICES:
            data = raw.load(task, device)
            start = marks.start(task, device)[0]
            acc, gyro = [x[x[:, 0] >= start] for x in (data['ACCE'], data['GYRO'])]
            events = coast.detect(acc, gyro)
            t = acc[len(acc)//2, 0]
            early = coast.detect(acc[acc[:, 0] <= t], gyro[gyro[:, 0] <= t])
            np.testing.assert_array_equal(early, events[events[:, 0] <= t])
            forecasts[task, device] = events
    rows = {}
    for (task, device), events in forecasts.items():
        out = b.grade(events, marks.labels(task, device), task == 'AS5')
        rows.setdefault(task, {})[device] = out
    print(rows['AS5'], 'outside', sum(x['outside'] for d in rows.values() for x in d.values()),
          flush=True)
    return rows


def main():
    src = version()
    tasks = nist()
    data = other()
    if src != version():
        raise ValueError('Changed source')
    a.source.write(a.HERE/'coast.json', dict(source=src, tasks=tasks, validation=data))


if __name__ == '__main__':
    main()
