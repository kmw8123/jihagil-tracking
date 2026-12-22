"""Cross-fit the walking grids on training routes only. Do not export surveys."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from walking_signal.fit import (ROOT,YEARS,N,VAL,DEPTH,features,examples,causal,motion_file,
                                 train_fixes,ExtraTreesClassifier,PRIVATE,save,load,checksum,verify,xy)
from signal_match.gate import folds
from signal_match.score import seq,undirected

HERE=Path(__file__).resolve().parent
OUT=PRIVATE.parent/'route_vote01'


def file(yr,i):
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Use external data directory')
    if yr not in YEARS or not 0<=i<N[yr]:raise ValueError('Training only')
    return OUT/yr/f'train-{i:03}.npz'


def run(yr):
    rows=list(examples(yr))
    marks=list(train_fixes(yr))
    assert len(rows)==len(marks)==N[yr]
    routes=[undirected(seq(y)) for y in marks]
    groups=folds(marks)
    stats=[]
    for k in range(4):
        a=np.flatnonzero(groups!=k)
        b=np.flatnonzero(groups==k)
        if {routes[j] for j in a}&{routes[j] for j in b}:raise ValueError('Route repeated across folds')
        x,pts,y,w,_=features([rows[i] for i in a],'combined')
        cols=np.ptp(x,axis=0)>1.e-7
        model=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
                     random_state=17113,n_jobs=1,class_weight='balanced')
        model.fit(x[:,cols],y,sample_weight=w)
        assert np.array_equal(model.classes_,np.arange(len(pts)))
        ticks=0
        for j in b:
            v,obs=rows[j][3],rows[j][-1]
            raw,ok=obs['combined']
            p=model.predict_proba(causal(raw,v,'combined')[:,cols])
            p[~ok]=0.
            ticks+=len(p)
            # A cache hit must agree with a new fit.
            save(file(yr,j),pts=pts,prob=p.astype('f4'),fold=k)
        stats.append(dict(fit=len(a),held=len(b),cells=len(pts),samples=len(y),ticks=ticks))
        print(yr,k,'=>',len(b),ticks,flush=True)
    return dict(groups=len(set(routes)),records=len(rows),folds=stats)


def lock():
    return {n:checksum(ROOT/n) for n in ('route_vote/PLAN.md','route_vote/prepare.py',
       'walking_signal/train_lock.json','walking_signal/fit.py','signal_match/gate.py',
       'walking_signal/realtime.json')}


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'crossfit.json',dict(zip(YEARS,pool.map(run,YEARS),strict=True)))
