"""How often does the displayed error carry over to another actual mark?"""
from collections import Counter
import numpy as np
from uah_trial import compare
from outage import replay
from . import assessment,memory,prepare,predict
from .prepare import sv,HERE


def summarize(ok,age):
    ok = np.asarray(ok,bool)
    age = np.asarray(age,float)
    if not len(ok) or age.shape!=ok.shape or np.isnan(age).any() or (age<0.).any():
        raise ValueError('Expected one age per measured mark')
    missed = ~ok
    prior = np.r_[False,missed[:-1]]
    old = age>15.
    fresh = age<=5.
    # Do not assign a trajectory between marks. The run is a number of
    # consecutive misses, not a count of seconds spent off the true path.
    edges = np.flatnonzero(np.diff(np.r_[0,missed,0]))
    length = edges[1::2]-edges[::2]
    return Counter(n=len(ok),misses=int(missed.sum()),new=int((missed&~prior).sum()),
                   repeated=int((missed&prior).sum()),recovered=int((ok&prior).sum()),
                   end=int(missed[-1]),two_or_more=int((length>=2).sum()),
                   three_or_more=int((length>=3).sum()),old=int(old.sum()),
                   old_missed=int((old&missed).sum()),old_persistent=int((old&missed&prior).sum()),
                   old_recovered=int((old&ok&prior).sum()),fresh=int(fresh.sum()),
                   fresh_new=int((fresh&missed&~prior).sum())),int(length.max(initial=0))


def score_rows(rows):
    out = {}
    for mode in replay.MODES:
        parts = {}
        for variant in ('prior','field'):
            counts = Counter()
            longest = []
            for t,origin,y,views,age in rows:
                ok = compare.success(compare.evaluate(t,views[mode][variant],y,origin))
                k = t.searchsorted(y[1:,0],side='right')-1
                seconds = np.where(k<0,np.inf,age[mode][k]+y[1:,0]-t[k])
                c,m = summarize(ok,seconds)
                counts.update(c)
                longest.append(m)
            parts[variant] = dict(counts,longest=max(longest))
        out[mode] = parts
    return out


def generate(i):
    a,d = prepare.load(i),predict.load(i)
    z,p = d['field_z'],d['field_p']
    v = a['velocity']
    peaks = memory.clusters(z,p,np.zeros_like(p))
    loc = memory.consensus(*peaks,a['none'][:,2],v)
    age = {m:a[m+'_age'] for m in replay.MODES}
    views = {m:dict(prior=a[m],field=memory.render(a[m],age[m],v,*loc)) for m in replay.MODES}
    return views,age


def main():
    ref = sv.train.jsonfile(HERE/'memory.json')
    doc = {}
    for group in ('development','regression'):
        displays = {i:generate(i) for i in replay.ids(group)}
        labels = assessment.labels(group)
        doc[group] = score_rows([(t,origin,y,*displays[i]) for i,(_,_,t,origin,y) in labels.items()])
        for mode,parts in doc[group].items():
            for name,info in parts.items():
                if info['n']-info['misses']!=ref[group][mode]['scores'][name]['pass5']:
                    raise ValueError('Changed totals')
        print(group,doc[group]['full'])
    sv.train.dump(HERE/'episodes.json',dict(source={k:sv.train.digest(HERE/k)
                  for k in ('episodes.py','memory.json')},**doc))


if __name__=='__main__':
    main()
