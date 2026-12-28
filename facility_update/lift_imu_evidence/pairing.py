"""Post-hoc check of within-interval event order and of unmatched alarm tails."""
import json
import numpy as np
from perfloc_track import marks
from .run import HERE, digest, store, predict, score, NAMES


def grouped(cases):
    columns = [NAMES.index(name) for name in ('departure', 'braking')]
    linked = []
    discordant = duplicate = outside = 0
    for (task, unit), (predictions, _) in cases.items():
        labels = marks.labels(task, unit)
        edge = (round(1000*labels[-1, 0])-round(1000*labels[0, 0]))/1000
        tail = predictions[np.arange(1, len(predictions)+1)*.25 > edge]
        outside += int(np.count_nonzero(tail[:, columns]))
        if task != 'AS5':
            continue
        for mode, d, rows, offsets, _ in score(predictions, labels, 'lift'):
            if mode != 'lift':
                continue
            motion = np.flatnonzero(rows[:, columns[0]] == d)
            brakes = np.flatnonzero(rows[:, columns[1]] == d)
            duplicate += int(len(motion) > 1)
            for end in brakes:
                options = motion[motion < end]
                if not len(options):
                    discordant += 1
                else:
                    linked.append(offsets[end]-offsets[options[-1]])
    return dict(linkedBrakingEvents=len(linked), noPrecedingDepartureInInterval=discordant,
                duplicateDepartureIntervals=duplicate,
                extraWaitFromLastDepartureSeconds=(np.round(
                    np.quantile(linked, [0., .5, 1.]), 3).tolist() if linked else None),
                outsideSurveyTailEvents=outside)


if __name__ == '__main__':
    cases, _ = predict()
    data = grouped(cases)
    data['postHoc'] = True
    data['code'] = digest((HERE/'pairing.py').read_bytes().replace(b'\r\n', b'\n'))
    data['source'] = json.loads((HERE/'lock.json').read_text('utf8'))['predictions']
    store('pairs.json', data)
    print(json.dumps(data))
