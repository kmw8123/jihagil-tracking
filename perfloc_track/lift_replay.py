"""Replay pressure-free lift cues before seeing any post-launch dot."""
import json
import numpy as np
from perfloc_source import height
from . import lift, raw, marks, learn, score


def grade(events, labels, lift_run):
    times = events[:, 0]
    valid = (times > labels[0, 0]) & (times <= labels[-1, 0])
    n = int(valid.sum())
    if not lift_run:
        return dict(onsets=n, outside=n)
    a, b = height.spans(labels[:, 3])
    hits = missed = wrong = duplicate = used = 0
    for start, end in zip(a, b, strict=True):
        mask = (times > labels[start, 0]) & (times <= labels[end, 0])
        answer = np.sign(labels[end, 3]-labels[start, 3])
        predicted = events[mask, 1]
        used += len(predicted)
        if len(predicted) == 0:
            missed += 1
        elif len(predicted) > 1:
            duplicate += 1
        elif predicted[0] != answer:
            wrong += 1
        else:
            hits += 1
    return dict(rides=len(a), correct=hits, missing=missed, wrong=wrong,
                duplicate=duplicate, onsets=n, outside=n-used)


def version():
    return score.version() | {k: learn.digest(raw.ROOT/k) for k in (
        'perfloc_track/lift.py', 'perfloc_track/lift_replay.py')}


def main():
    src = version()
    manifest = raw.ready()
    predictions = {}
    for task in raw.TASKS:
        for device in raw.DEVICES:
            data = raw.load(task, device)
            start = marks.start(task, device)[0]
            acc, gyro = [a[a[:, 0] >= start] for a in (data['ACCE'], data['GYRO'])]
            events = lift.detect(acc, gyro)
            prefix = acc[:len(acc)//2]
            cutoff = prefix[-1, 0]
            early = lift.detect(prefix, gyro[gyro[:, 0] <= cutoff])
            np.testing.assert_array_equal(early, events[events[:, 0] <= cutoff])
            predictions[task, device] = events
    if manifest != raw.ready() or src != version() or len(predictions) != 24:
        raise ValueError('Rerun lift replay')
    rows = {}
    for (task, device), events in predictions.items():
        labels = marks.labels(task, device)
        rows.setdefault(task, {})[device] = grade(events, labels, task == 'AS5')
    print(rows['AS5'], 'outside', sum(v['outside'] for r in rows.values() for v in r.values()))
    (score.HERE/'lift_replay.json').write_text(json.dumps(dict(source=src, tasks=rows),
        allow_nan=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
