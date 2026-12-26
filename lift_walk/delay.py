"""After-the-fact error analysis only. No refitting on validation, tolerance or relabeling."""
from collections import Counter
from threadpoolctl import threadpool_limits
import numpy as np
from .dataset import review,run,HERE,require,load,POSITIONS
from .study import forests
from .stairs import segments,features,alerts

def reasons(y,fires):
    counts=Counter()
    seen=set()
    group=segments(y)
    for t,d in fires:
        inside=[a for a,b,s in group if a<=t<b]
        if inside:
            if inside[0] in seen:counts['repeat']+=1
            seen.add(inside[0])
            continue
        # Two consecutive decisions, each with a 160-sample trailing window,
        # can see activity up to 199 samples before the present tick.
        prev=[(b,s) for a,b,s in group if b<=t and b>t-199]
        coming=any(t<a<=t+200 for a,b,s in group)
        if prev:counts['overlapSame' if prev[-1][1]==d else 'overlapOpposite']+=1
        elif coming:counts['before']+=1
        else:
            counts['far']+=1
            if y[t]==1:counts['farWalk']+=1
    return counts

def diagnostic():
    val=review.read(HERE/'validation.json')
    require(val['study']==review.stamp(HERE/'freeze.json'),'Version')
    cfg,models,who=forests()
    require(cfg==review.read(HERE/'freeze.json'),'Frozen forests')
    data,key=load('validation')
    require(key==val['data'] and not who&{p for p,x,y in data},'Validation')
    stats={name:{k:Counter() for k in POSITIONS} for name in ('acceleration','fused')}
    for _,x,y in data:
        for j,place in enumerate(POSITIONS):
            t,u=features(x[:,j])
            for clf,name in zip(models,stats,strict=True):
                seq=alerts(clf.predict_proba(u[:,:clf.n_features_in_]).round(10),t)
                stats[name][place].update(reasons(y,seq))
    for name,table in stats.items():
        for place,counts in table.items():
            expect=val['stairs'][name]['perPosition'][place]
            require(counts['repeat']==expect['extras']['repeats'] and
                sum(counts.values())-counts['farWalk']==expect['unmatched'],'Counts')
        table['combined']=sum(table.values(),Counter())
        print(name,dict(table['combined']))
    run.save(HERE/'delay.json',dict(validation=review.stamp(HERE/'validation.json'),
            diagnostic=review.stamp(HERE/'delay.py'),postHoc=True,statistics=stats))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        diagnostic()
