"""Post-hoc audit of directional reversals in the original survey segments."""
from collections import Counter
import numpy as np
from lift_inertial import review, run
from lift_inertial.signals import require
from perfloc_source.height import spans
from perfloc_track import marks
from . import trial

HERE = trial.HERE


def signature():
    return {k:review.stamp(HERE/k) for k in ('AUDIT.md','audit.py','lock.json','report.json')}


def classify(frames, outputs, labels, task):
    elapsed = (np.rint(labels[:,0]*1000)-round(labels[0,0]*1000))/1000.
    y = labels[:,3]
    times = np.array([r[0] for r in frames])
    ends = np.searchsorted(times,elapsed,side='right')
    a,b = spans(y)
    streams = dict(old=np.array([r[3] for r in frames]), onset=np.array([v[0] for v in outputs]),
                   active=np.array([v[1] for v in outputs]),
                   lift=np.array([r[4][0] if r[4] else 0 for r in frames]),
                   liftOnset=np.array([v[2] for v in outputs]))
    desc = Counter(pairs=len(y)-1,segments=len(a),reversed=0,deep=0,maximumMm=0)
    out = {k:Counter(right=0,opposite=0,missing=0,reverseSegment=0,priorMeasured=0,
                     localOpposite=0,localFlat=0,localForward=0,priorOrLocal=0)
           for k in streams}
    for i,j in zip(a,b,strict=True):
        target = int(np.sign(y[j]-y[i]))
        adverse = float(max(0.,-np.min((y[i:j+1]-y[i])*target)))
        desc.update(reversed=int(adverse>.4),deep=int(adverse>1.5))
        desc['maximumMm'] = max(desc['maximumMm'],round(adverse*1000))
        for key, p in streams.items():
            v = out[key]
            active = np.flatnonzero(p[ends[i]:ends[j]])
            if not len(active):
                v['missing'] += 1
                continue
            first = ends[i]+active[0]
            if p[first] == target:
                v['right'] += 1
                continue
            now = times[first]
            k = int(np.searchsorted(elapsed,now,side='left'))
            require(i < k <= j,'Unbracketed first event')
            shift = target * (y[k]-y[k-1])
            before = bool(np.min((y[i:k]-y[i])*target)<-.4)
            v.update(opposite=1,reverseSegment=int(adverse>.4),priorMeasured=int(before),
                     localOpposite=int(shift<-.4),localFlat=int(abs(shift)<=.4),
                     localForward=int(shift>.4),priorOrLocal=int(before or shift<-.4))
    adjacent = {}
    for key in ('old','active'):
        v = Counter(moving=0,right=0,wrong=0,missing=0,uncertain=0,uncertainWithSignal=0)
        for i, change in enumerate(np.diff(y)):
            q = streams[key][ends[i]:ends[i+1]]
            signals = q[q!=0]
            if abs(change) <= .4:
                v.update(uncertain=1,uncertainWithSignal=int(len(signals)>0))
                continue
            v['moving'] += 1
            v['missing' if len(signals)==0 else
              'right' if signals[0]==np.sign(change) else 'wrong'] += 1
        adjacent[key] = v
    return desc, out, adjacent


def results(walks, choices, pin):
    fixed = review.read(HERE/'report.json')['results']
    rows = {}
    for task in ('AS4','AS5'):
        survey, out, adjacent = None, {}, {}
        for key in walks:
            if key[0] != task:
                continue
            desc, s, a = classify(walks[key],choices[key],marks.labels(*key),task)
            if survey is None:
                survey = desc
            require(desc==survey,'Different survey per phone')
            for store, values in ((out,s),(adjacent,a)):
                for name, counts in values.items():
                    store.setdefault(name,Counter()).update(counts)
        for k,c in out.items():
            require(c['localFlat']+c['localOpposite']+c['localForward']==c['opposite']
                    and c['right']+c['opposite']+c['missing']==survey['segments']*4,'Counts')
            if k!='active':
                f=fixed[task]['lift' if k.startswith('lift') else 'pressure'][
                    'previous' if k in ('old','lift') else 'candidate']['interval']
                require((c['right'],c['opposite'],c['missing'])==
                        (f['right'],f['wrong'],f['missing']),'Reference mismatch')
        for c in adjacent.values():
            require(c['moving']==c['right']+c['wrong']+c['missing'] and
                    c['moving']+c['uncertain']==4*survey['pairs'],'Pair accounting')
        rows[task]=dict(survey=survey,first=out,adjacent=adjacent)
    require(pin==signature(),'Source changed')
    run.save(HERE/'audit.json',dict(source=pin,postHoc=True,fieldVerified=False,
                                   independentTest=False,results=rows))
    print(rows['AS4']['first']['old'],rows['AS4']['adjacent'])


if __name__=='__main__':
    pin = signature()
    original, candidate, seal = trial.project()
    require(review.read(HERE/'lock.json')==seal,'Sealed outputs')
    results(original, candidate, pin)
