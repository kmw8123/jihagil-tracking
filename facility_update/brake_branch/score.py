"""Only load survey labels after locking predictions and checking both replays."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from perfloc_track import marks
from ..lift_imu_evidence import horizontal
from .model import NAMES


def counts(values):
    return values.sum(axis=0).tolist()


def signals(rows):
    def outcomes(k):
        samples = [events[:,k] for d,events in rows]
        labels = [d for d,events in rows]
        idx = [np.flatnonzero(s) for s in samples]
        first = [int(s[i[0]]) if i.size else 0 for s,i in zip(samples,idx)]
        ticks = [float(i[0]+1)/2 for i in idx if i.size]
        return dict(count=sum(len(i) for i in idx),
                    activated=sum(int(bool(q)) for q in first),
                    firstCorrect=sum(int(d and q==d) for d,q in zip(labels,first)),
                    anyOpposite=sum(int(d and np.any(s==-d)) for d,s in zip(labels,samples)),
                    falseOutside=sum(int(d==0 and q!=0) for d,q in zip(labels,first)),
                    silent=sum(int(q==0) for q in first),
                    medianSecondsFromGridStart=float(np.median(ticks)) if ticks else None)
    return dict(intervals=len(rows), start=outcomes(0), brake=outcomes(1))


def compare(errors,threshold):
    ok = errors<=threshold
    x,y = ok[:,0],ok[:,1]
    return dict(both=int((x & y).sum()), onlyWalk=int((x & ~y).sum()),
                onlyVertical=int((~x & y).sum()), neither=int((~x & ~y).sum()),
                success=counts(ok), acquiredVsWalk=counts(~x[:,None] & ok),
                lostVsWalk=counts(x[:,None] & ~ok))


def stats(rows):
    errors = np.array([np.abs(np.abs(d.sum(axis=0))-t) for t,d,*_ in rows])
    v = np.concatenate([d for t,d,*_ in rows])
    furthest = np.array([np.abs(d.cumsum(axis=0)).max(axis=0,initial=0) for t,d,*_ in rows])
    excess = np.abs(np.concatenate([s for _,_,_,_,s,_ in rows]))
    group = [(d,e) for _,_,d,e,_,_ in rows]
    return dict(tailsWithoutOutput=sum(n for *_,n in rows),
                backwardTicks=counts((np.conj(v[:,:1])*v).real < -1e-8),
                changedTicks=counts(np.abs(v-v[:,:1]) > 1e-8),
                totalMovementMetres=np.abs(v).sum(axis=0).round(5).tolist(),
                meanFurthestMetres=furthest.mean(axis=0).round(5).tolist(),
                maxFurthestMetres=furthest.max(axis=0).round(5).tolist(),
                adjustedTicks=int((excess>1e-8).sum()),
                maxAdjustment=float(round(excess.max(initial=0),5)),
                three=compare(errors,3), five=compare(errors,5), events=signals(group))


def evaluate(outputs):
    report = horizontal.evaluate({k:x for k,(x,_,_) in outputs.items()})
    report['order'] = list(NAMES)
    report['scoring'] = horizontal.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))
    reference = json.loads((horizontal.HERE.parent/'brake_return'/'report.json').read_text('utf8'))
    assert reference['order'][7]=='vertical'
    groups = defaultdict(list)
    for (task, unit), (v,events,due) in outputs.items():
        y = marks.labels(task, unit)
        secs = (np.rint(y[:, 0]*1000)-round(y[0, 0]*1000))/1000.
        for i,h in enumerate(np.diff(y[:,3])):
            key = 'stairs' if task=='AS4' else 'lift' if abs(h)>=2.5 else 'adjacent'
            t = float(np.linalg.norm(y[i+1,1:3]-y[i,1:3]))
            start,end = (int(np.floor(2*secs[j])) for j in (i,i+1))
            segment = v[start:end]
            groups[key].append((t,segment,int(np.sign(h)) if key=='lift' else 0,
                                events[start:end],due[start:end],end-start-len(segment)))
    for k,rows in groups.items():
        row = report['result'][k]
        for metric,values in row.items():
            prior = reference['result'][k][metric]
            if isinstance(values,list):
                assert [prior[0],prior[7],prior[0]]==values[:3]
            else:
                assert prior==values
        row.update(stats(rows))
    for sign in (1,-1):
        report['up' if sign>0 else 'down'] = signals([
            (d,e) for _,_,d,e,_,_ in groups['lift'] if d==sign])
    return report
