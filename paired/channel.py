"""Validate a recovery rule on 2022 sessions lacking pressure at start."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from channel_floor.model import fit,predict,validation_obs
from .recover import setup,recover,tracks,jobs,report
from .cache import HERE,dump,record

def confirm(f,levels,radio,threshold,hold):
    # Track relative motion after correcting a persistent absolute offset.
    idx=int(np.searchsorted(levels,f[0]))
    prev=idx
    seq=f.copy()
    age=0
    last=-100
    for i,z in enumerate(f):
        if i and z!=f[i-1]:
            idx=max(0,min(len(levels)-1,idx+int(np.sign(z-f[i-1]))))
            last=i
            age=0
        scores=radio[i]
        j=int(np.argmax(scores))
        if not np.isfinite(scores).all() or scores[j]<threshold or j==idx:
            age=0
        else:
            age=age+1 if prev==j else 1
            prev=j
            if age>=hold and i-last>=hold:
                idx=j
                age=0
                last=i
        seq[i]=levels[idx]
    return seq

def alternatives(f,levels,ev,p):
    return dict(v3=f,prior=recover(f,levels,*ev,weight=0.,radio=p),
         mixed=recover(f,levels,*ev,weight=.025,radio=p),
         fast=confirm(f,levels,p,.50,8),steady=confirm(f,levels,p,.60,20),
         strict=confirm(f,levels,p,.70,32))

def worker(item):
    job,p=item
    x,g,links,f,ev=setup(job)
    assert np.array_equal(g['levels'],[0,1,2])
    variants=alternatives(f,g['levels'],ev,p)
    return tracks(job,x,g,links,variants)

if __name__=='__main__':
    clf=fit()
    rows=[(j,predict(clf,validation_obs(j[2]),record(j)[2]['t'])) for j in jobs('validation')]
    with ProcessPoolExecutor(max_workers=4) as pool:
        res=report(pool.map(worker,rows))
    dump(HERE/'channel_validation.json',res)
