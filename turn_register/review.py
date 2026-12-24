"""Paired release audit across different floor estimators without changing any prediction."""
import json
from collections import Counter,defaultdict
import numpy as np
from signal_match.score import seq,undirected
from floor_atlas.conditional import interval
from route_transfer import evaluate as ev
from . import read,cache,pace,save,digest,check,stamp


def version():
    return stamp('review.py pace.py pace.json pace-scores.json inputs.json ../tracking/evaluate.py '
                 '../route_transfer/evaluate.py ../signal_match/score.py ../floor_atlas/conditional.py')


def comparison(base,new):
    counts=Counter(points=len(base))
    for lim in (3,5):
        p=(base[:,0]<=lim)&(base[:,1]==1)
        a=(new[:,0]<=lim)&(new[:,1]==1)
        counts.update({'prior'+str(lim):int(p.sum()),'after'+str(lim):int(a.sum()),
            'gain'+str(lim):int((a&~p).sum()),'loss'+str(lim):int((~a&p).sum())})
    for k,d in [('before',base),('after',new)]:
        counts.update({k+'_floor':int(d[:,1].sum()),k+'_missing':int((~np.isfinite(d[:,0])).sum())})
    return counts


def main():
    src=version()
    out={}
    folds=defaultdict(dict)
    for (s,i,d),(site,j,_,q) in zip(cache.rows(),pace.frozen(),strict=True):
        check((s,i)==(site,j),'Walk order')
        y=ev.truth(s,i)
        route=(s,undirected(seq(y)))
        current=ev.evaluate(d['t'],q['inertial'],y,d['origin'])
        for k in ('protected','fused','base'):
            old=ev.evaluate(d['t'],d[k],y,d['origin'])
            by=out.setdefault(k,defaultdict(Counter))
            for group,m in [('all',np.ones(len(old),bool)),('change',old[:,2]==1),
                            ('gyro' if bool(d['gyro']) else 'no_gyro',np.ones(len(old),bool)),
                            (s,np.ones(len(old),bool))]:
                pair=comparison(old[m],current[m])
                by[group].update(pair)
                if group=='all':
                    folds[k].setdefault(route,np.zeros(2,int))[:]+=[len(old),pair['gain5']-pair['loss5']]
    paired={}
    for k,items in folds.items():
        values=np.stack(list(items.values()))
        paired[k]=interval(items)|dict(equal_delta=round(float(100.*np.mean(values[:,1]/values[:,0])),4))
        print(k,dict(out[k]['all']),paired[k])
    check(src==version(),'Result drift')
    save('review',dict(source=src,paired=paired,groups=out))


if __name__=='__main__':
    main()
