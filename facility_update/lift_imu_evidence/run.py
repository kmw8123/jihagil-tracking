"""Reused development data only. Predictions are sealed before opening later markers."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from perfloc_track import raw, marks
from .detector import Output, summarize, replay, inject

HERE = Path(__file__).resolve().parent
NAMES = Output._fields


def digest(data):
    return sha256(data).hexdigest()


def script():
    return {name: digest((HERE/name).read_bytes().replace(b'\r\n', b'\n'))
            for name in ('run.py', 'detector.py', 'PLAN.md',
                         '../../perfloc_track/raw.py', '../../perfloc_track/marks.py')}


def store(name, result):
    text = json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False)+'\n'
    path = HERE/name
    if path.exists():
        if path.read_text('utf8') != text:
            raise ValueError('Existing diagnostic changed')
    else:
        with path.open('x', encoding='utf8', newline='\n') as file:
            file.write(text)


def predict():
    provenance = script()
    manifest = raw.ready()
    source = digest(json.dumps(manifest, sort_keys=True).encode('utf8'))
    cases = {}
    challenge = []
    fingerprint = sha256()
    for task in marks.TASKS:
        for unit in raw.DEVICES:
            data = raw.load(task, unit)
            launch = marks.start(task, unit)[0]
            bins = summarize(data, launch)
            cutoff = launch+(len(bins)//2)*.25
            partial = {k:v[v[:, 0] <= cutoff] for k, v in data.items()}
            lead = summarize(partial, launch, cutoff)
            np.testing.assert_equal(np.array(lead), np.array(bins[:len(lead)]))
            predictions = replay(bins)
            assert len(lead) == len(bins)//2
            assert replay(lead) == predictions[:len(lead)]
            fingerprints = np.asarray(predictions, dtype='i1')
            fingerprint.update(fingerprints.tobytes())
            cases[task, unit] = (fingerprints, bool(len(data['PRES'])))
            if task != 'AS5':
                for d in (1, -1):
                    test = np.array(list(inject(bins, d)), dtype='i1')
                    fingerprint.update(test.tobytes())
                    challenge.append((d, test))
        print('Replayed development scenario', len(cases)//4, flush=True)
    assert provenance == script()
    store('lock.json', dict(files=provenance, source=source, sequences=len(cases),
                           prefixChecks=len(cases), predictions=fingerprint.hexdigest(),
                           ticks=sum(len(x[0]) for x in cases.values())))
    return cases, challenge


def score(rows, labels, mode):
    """Use arrival times (left, right], never interpolate survey coordinates."""
    elapsed = (np.rint(labels[:, 0]*1000)-round(labels[0, 0]*1000))/1000.
    height = np.diff(labels[:, 3])
    intervals = []
    for a, b, diff in zip(elapsed[:-1], elapsed[1:], height, strict=True):
        d = 0
        if mode == 'lift':
            if abs(diff) < 2.5:
                assert abs(diff) <= .4
                mode_now = 'adjacent'
            else:
                mode_now = mode
                d = 1 if diff > 0 else -1
        else:
            mode_now = mode
        stop = min(len(rows), int(np.floor(b*4)))
        start = int(np.floor(a*4))
        offsets = np.arange(start+1, stop+1)*.25-a
        intervals.append((mode_now, d, rows[start:stop], offsets, b-a))
    return intervals


def events(items):
    report = {'intervals': len(items)}
    for k, name in enumerate(NAMES):
        hit = wrong = silent = total = 0
        delay = []
        before = []
        for _, d, rows, offsets, duration in items:
            signals = rows[:, k]
            total += int(np.count_nonzero(signals))
            if not np.any(signals):
                silent += 1
            elif not d or np.any(signals == -d):
                wrong += 1
            else:
                hit += 1
                lag = offsets[np.flatnonzero(signals == d)[0]]
                delay.append(float(lag))
                before.append(float(duration-lag))
        assert hit+wrong+silent == len(items)
        outcome = dict(correctOnly=hit, oppositeOrFalse=wrong, silent=silent, signals=total)
        if delay:
            outcome.update(medianFromFirstMarkSeconds=round(float(np.median(delay)), 3),
                           medianBeforeNextMarkSeconds=round(float(np.median(before)), 3),
                           withinFiveSeconds=sum(x <= 5 for x in delay))
        report[name] = outcome
    return report


def evaluate(cases, challenge):
    roles = {'AS1':'otherWalk', 'AS2':'otherWalk', 'AS3':'otherWalk',
             'AS4':'stairs', 'AS5':'lift', 'AS6':'cart'}
    all_rows = []
    for (task, unit), (predictions, has_pressure) in cases.items():
        labels = marks.labels(task, unit)
        all_rows.extend((has_pressure, r) for r in score(predictions, labels, roles[task]))
    by_category = {group:events([r for _, r in all_rows if r[0] == group])
                   for group in ('lift', 'adjacent', 'stairs', 'otherWalk', 'cart')}
    assert by_category['lift']['intervals'] == 24 and by_category['adjacent']['intervals'] == 48
    assert len(all_rows) == 4148
    vertical = [(has, r) for has, r in all_rows if r[0] == 'lift']
    by_pressure = {key:events([r for has, r in vertical if has == required])
                   for key, required in [('present', True), ('absent', False)]}
    by_direction = {key:events([r for _, r in vertical if r[1] == d])
                    for key, d in [('up', 1), ('down', -1)]}
    perturbed = {}
    for name, d in [('up', 1), ('down', -1)]:
        blocks = np.concatenate([r for sign, r in challenge if sign == d])
        counts = np.count_nonzero(np.any(blocks != 0, axis=1), axis=0)
        perturbed[name] = dict(blocks=len(blocks), **dict(zip(NAMES, counts.tolist(), strict=True)))
    return dict(developmentOnly=True, independentTrial=False, fieldVerified=False,
                deployed=False, byCategory=by_category, byPressure=by_pressure,
                byDirection=by_direction, syntheticPressureOnOtherActivities=perturbed)


if __name__ == '__main__':
    data, control = predict()
    result = evaluate(data, control)
    store('results.json', result)
    print(json.dumps(result))
