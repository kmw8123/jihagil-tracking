"""Estimate the ceiling on inertial suppression outside observed lift segments."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np

from perfloc_track import raw, marks
from ..lift_imu_evidence import horizontal
from ..lift_imu_evidence.detector import summarize
from .model import signs
from .run import HERE, store, read

EMPTY = (0, 'moving', 0., 0., False, 0)


def pulses(bins):
    return np.asarray([signs(EMPTY, bins[j:j+2])[1]
                       for j in range(0, len(bins)-1, 2)], dtype='i1')


def version():
    return {k:horizontal.digest((HERE/k).read_bytes().replace(b'\r\n', b'\n'))
            for k in ('NONLIFT.md','nonlift.py','model.py','../lift_imu_evidence/detector.py')}


def predict():
    original = read(horizontal.HERE/'lock.json')
    source = horizontal.digest(json.dumps(raw.ready(),sort_keys=True).encode('utf8'))
    if original['source'] != source or horizontal.script() != original['files']:
        raise ValueError('Unexpected source')
    code = version()
    cases = {}
    seal = sha256()
    for task in marks.TASKS:
        for unit in raw.DEVICES:
            launch = marks.start(task, unit)[0]
            bins = summarize(raw.load(task,unit),launch)
            out = pulses(bins)
            np.testing.assert_equal(pulses(bins[:len(out)]),out[:len(out)//2])
            np.testing.assert_equal(pulses([x._replace(pressure=np.nan) for x in bins]),out)
            cases[task,unit] = out
            seal.update(len(out).to_bytes(8,'little')+out.tobytes())
    if version() != code or len(cases) != 24:
        raise ValueError('Unexpected code or records')
    store('nonlift_lock.json',dict(source=source,code=code,predictions=seal.hexdigest(),
         streams=len(cases),frames=sum(len(z) for z in cases.values())))
    return cases


def stats(records):
    return {'intervals':len(records),'frames':sum(len(p) for p in records),
            'affectedIntervals':sum(bool(np.any(p)) for p in records),
            'affectedFrames':sum(int(np.count_nonzero(p)) for p in records)}


def evaluate(cases):
    groups = defaultdict(list)
    for (task,unit),signals in cases.items():
        labels = marks.labels(task,unit)
        ticks = np.floor((np.rint(labels[:,0]*1000)-round(labels[0,0]*1000))/500).astype(int)
        for i,dh in enumerate(np.diff(labels[:,3])):
            if task == 'AS5':
                name = 'lift' if abs(dh)>=2.5 else 'adjacent'
            else:
                name = {'AS4':'stairs','AS6':'cart'}.get(task,'walkAndOther')
            groups[name].append(signals[ticks[i]:ticks[i+1]])
    report = {key:stats(sequences) for key,sequences in groups.items()}
    rest = stats([v for k,values in groups.items() if k!='lift' for v in values])
    if report['lift']['intervals']!=24 or rest['intervals']!=4124:
        raise ValueError('Changed evaluation')
    return dict(developmentOnly=True, independentTrial=False, deployed=False,
                magnitudeOnly=True, summary=report, nonLift=rest)


if __name__ == '__main__':
    signals = predict()
    result = evaluate(signals)
    store('nonlift.json',result)
    print(json.dumps(result))
