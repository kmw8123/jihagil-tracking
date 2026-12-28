"""Survey labels are accessed after the full prediction digest is fixed."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from perfloc_track import marks
from ..lift_imu_evidence import horizontal
from .model import ARMS


def counts(values):
    return values.sum(axis=0).tolist()


def add_stats(pairs):
    errors = np.array([np.abs(np.abs(d.sum(axis=0))-t) for t,d,_,_ in pairs])
    v = np.concatenate([d for _,d,_,_ in pairs])
    altered = np.abs(v-v[:, :1]) > 1e-7
    dot = (np.conj(v[:, :1])*v).real
    reverse = dot < -1e-8
    above3 = errors > 3
    above5 = errors > 5
    return dict(changedTicks=counts(altered), backwardTicks=counts(reverse),
                stoppedTicks=counts(altered & (np.abs(v) < 1e-8)),
                improvedOverBrake=counts(errors < errors[:, 2:3]-1e-7),
                worseThanBrake=counts(errors > errors[:, 2:3]+1e-7),
                acquiredThree=counts(above3[:, :1] & ~above3),
                lostThree=counts(~above3[:, :1] & above3),
                acquiredFive=counts(above5[:, :1] & ~above5),
                lostFive=counts(~above5[:, :1] & above5),
                totalMovementMetres=np.sum(np.abs(v),axis=0).round(5).tolist(),
                tailsWithoutOutput=sum(n for _,_,n,_ in pairs),
                aboveFiveWithoutBrake=counts(above5 & np.asarray([
                    [not modified] for _,_,_,modified in pairs])))


def evaluate(outputs):
    expected = json.loads((horizontal.HERE/'horizontal.json').read_text('utf8'))
    if horizontal.evaluate({k:v[:, :3] for k,v in outputs.items()}) != expected:
        raise ValueError('Control metrics differ')
    report = horizontal.evaluate(outputs)
    report['order'] = list(ARMS)
    report['scoring'] = {'script': horizontal.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))}
    groups = defaultdict(list)
    for (task, unit), v in outputs.items():
        y = marks.labels(task, unit)
        secs = (np.rint(y[:, 0]*1000)-round(y[0, 0]*1000))/1000.
        for i, h in enumerate(np.diff(y[:, 3])):
            key = 'stairs' if task == 'AS4' else 'lift' if abs(h) >= 2.5 else 'adjacent'
            t = float(np.linalg.norm(y[i+1, 1:3]-y[i, 1:3]))
            start, end = (int(np.floor(2*secs[j])) for j in (i,i+1))
            segment = v[start:end]
            changed = bool(np.any(np.abs(segment[:, 2]-segment[:, 0]) > 1e-7))
            groups[key].append((t, segment, end-start-len(segment), changed))

    for k, pairs in groups.items():
        row = report['result'][k]
        if row['frames'] != sum(len(v) for _,v,_,_ in pairs):
            raise ValueError('Incompatible survey count')
        row.update(add_stats(pairs))
        row['originalRestoreChangedIntervals'] = sum(int(modified) for _,_,_,modified in pairs)
    return report
