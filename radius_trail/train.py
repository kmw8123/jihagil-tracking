"""Learn conditional location reliability and incremental value on training routes only."""
from collections import Counter
import sys,joblib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from . import LOCAL,MODES,history,folds,read,save,source,digest,check


def version(mode):
    return folds.version()|source('history.py train.py folds-'+mode+'.json')


def utility(distance):
    return .60*(distance<=5.)+.25*np.exp(-.5*(distance/3.2)**2)+.15*np.exp(-distance/13.)


def samples(a,y,z):
    t=a['t']
    k=t.searchsorted(y[1:,0],side='right')-1
    check(len(k)>0 and k.min()>=0 and np.max(y[1:,0]-t[k])<=.501,'Bad label time')
    state=history.tracks(a)
    # Fit only to the real marked instant, never to interpolated evaluation truth.
    use=state['good'][k]&(a['base'][k,2]==y[1:,3])
    points,ok,x=history.features(state,k)
    ok&=use[:,None]
    d=abs(points-z[1:,None])
    scores=utility(d)
    gains=scores-scores[:,0:1]
    pos=ok[:,0]&(d[:,0]<=5.)
    recovered=ok[:,0]&~pos&((d<=5.)&ok).any(1)
    info=Counter(walks=1,marks=len(k),valid=int(use.sum()),prior=int(pos.sum()),
                 available=int(recovered.sum()),examples=int(ok.sum()))
    targets=np.stack([scores,gains],axis=2)
    # Each marker carries equal total weight regardless of the number of hypotheses.
    w=1./ok.sum(1).clip(1)
    return x[ok],targets[ok],np.broadcast_to(w[:,None],ok.shape)[ok],info


def fit(x,y,w):
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not (w>0.).all():
        raise ValueError('Invalid examples')
    return [HistGradientBoostingRegressor(max_iter=104,max_leaf_nodes=12,min_samples_leaf=95,
                l2_regularization=9.,learning_rate=.065,early_stopping=False,
                random_state=71428).fit(x,target,sample_weight=w/w.mean()) for target in y.T]


def file(mode):
    check(mode in MODES,'Unknown mode')
    return LOCAL/('value-'+mode+'.joblib')


def load(mode):
    lock=read('fit-'+mode)
    check(lock['source']==version(mode) and lock['weights']==digest(file(mode)),'Changed scorer')
    return joblib.load(file(mode))


def main(mode):
    src=version(mode)
    examples=[]
    totals=Counter()
    for a,y,z in folds.training(mode):
        x,v,w,counts=samples(a,y,z)
        examples.append((x,v,w))
        totals.update(counts)
    x,y,w=[np.concatenate(group) for group in zip(*examples)]
    check(totals['marks']==4032 and totals['walks']==311 and len(x)==totals['examples'],'Coverage')
    model=fit(x,y,w)
    check(src==version(mode) and not file(mode).exists(),'Frozen inputs or existing model')
    joblib.dump(model,file(mode),compress=1)
    save('fit-'+mode,dict(source=src,features=x.shape[1],counts=totals,weights=digest(file(mode))))
    print(mode,x.shape,totals,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
