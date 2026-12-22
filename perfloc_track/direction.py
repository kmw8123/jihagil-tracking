"""Emit direction pulses without supplying any measured start/end of a flight."""
import hashlib
import json

import numpy as np
from perfloc_source import height
from . import marks, raw, score, turns


def alarms(z):
    """8 s change, three consecutive votes. One onset per sustained excursion."""
    pulses = np.zeros(len(z), dtype=int)
    history = []
    previous = votes = active = quiet = 0
    for i, v in enumerate(z):
        if not np.isfinite(v):
            history.clear()
            previous = votes = active = quiet = 0
            continue
        history = (history+[v])[-17:]
        if len(history) < 17:
            continue
        delta = history[-1]-history[0]
        sign = int(np.sign(delta)) if abs(delta) >= 1. else 0
        votes = (votes+1 if sign == previous else 1) if sign else 0
        previous = sign
        quiet = quiet+1 if abs(delta) < .6 else 0
        if quiet >= 6:
            active = 0
        if votes >= 3 and sign != active:
            pulses[i] = active = sign
    return pulses


def measure(t, pulses, y):
    """Assign each emitted pulse to at most one nonoverlapping measured span."""
    q = (np.rint(y[:, 0]*1000.)-round(y[0, 0]*1000.))*.001
    a, b = height.spans(y[:, 3])
    matches = misses = opposite = mixed = repeats = used = 0
    for i, j in zip(a, b, strict=True):
        m = (t > q[i]) & (t <= q[j]) & (pulses != 0)
        signs = pulses[m]*np.sign(y[j, 3]-y[i, 3])
        used += len(signs)
        if not len(signs):
            misses += 1
        elif (signs > 0).all():
            matches += 1
            repeats += len(signs)-1
        elif (signs < 0).all():
            opposite += 1
        else:
            mixed += 1
    total = int(np.count_nonzero(pulses[t <= q[-1]]))
    return dict(spans=len(a), correct=matches, no_onset=misses, opposite=opposite, mixed=mixed,
                repeated_correct=repeats, onsets=total, outside=total-used)


def version():
    k = 'perfloc_track/direction.py'
    return score.version() | {k: hashlib.sha256((raw.ROOT/k).read_bytes().replace(
        b'\r\n', b'\n')).hexdigest()}


def main():
    src = version()
    manifest = raw.ready()
    predictions = {}
    for task in raw.TASKS:
        for device in raw.DEVICES:
            data = raw.load(task, device)
            t, values, _ = turns.predict(data, marks.start(task, device)[0])
            streams = {k: alarms(values[k]) for k in ('base', 'both')}
            for k in streams:
                cut = len(t)//2
                np.testing.assert_array_equal(alarms(values[k][:cut]), streams[k][:cut])
            predictions[task, device] = (t, streams, bool(len(data['PRES'])))
    tasks = {}
    for (task, device), (t, streams, equipped) in predictions.items():
        y = marks.labels(task, device)
        tasks.setdefault(task, {})[device] = dict(
            equipped=equipped, **{k: measure(t, v, y) for k, v in streams.items()})
    report = {}
    for task, cases in tasks.items():
        rows = [r for r in cases.values() if r['equipped']]
        report[task] = {k: {field: sum(r[k][field] for r in rows) for field in rows[0][k]}
                        for k in streams}
        print(task, report[task]['base'], report[task]['both']['correct'], flush=True)
    if src != version() or manifest != raw.ready():
        raise ValueError('Sources changed')
    (score.HERE/'direction.json').write_text(json.dumps(dict(source=src, tasks=tasks,
        equipped=report), allow_nan=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
