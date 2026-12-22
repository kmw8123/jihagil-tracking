"""Out-of-route predictions from training only; compact candidate utility regressor."""
import json
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from heading_drift.arbiter import pack,infer
from .motion import motion_file
from .score import seq,undirected
from .train import (train_fixes,observations,geo,catalogue,xy,YEARS,HERE,
                    checksum,verify,DEPTH)
from .confidence import FRACTIONS,features,objective


def folds(markers):
    lookup = {}
    return np.array([lookup.setdefault(undirected(seq(y)),len(lookup)) % 4 for y in markers])


def survey(yr):
    points = catalogue(yr)
    code = {tuple(v):i for i,v in enumerate(points)}
    rows = []
    for i,y in enumerate(train_fixes(yr)):
        with np.load(motion_file(yr,i),allow_pickle=False) as f:d=dict(f)
        t = d['t']
        x,ok = observations((yr,'train',i),t)['combined']
        coords = xy(y,d['origin'])
        ids = np.array([code[tuple(r)] for r in np.c_[coords,y[:,3]]])
        j = y[:,0].searchsorted(t).clip(1,len(y)-1)
        j -= (abs(t-y[j-1,0]) < abs(t-y[j,0])).astype(int)
        use = (abs(t-y[j,0])<=2.) & ok & (t<=y[-1,0])
        rows.append((y,d,x,ok,coords,x[use],ids[j[use]]))
    return rows,points


def examples(yr):
    rows,points = survey(yr)
    fold = folds([r[0] for r in rows])
    results = []
    sizes = []
    for k in range(4):
        train = [r for r,j in zip(rows,fold) if j!=k]
        held = [r for r,j in zip(rows,fold) if j==k]
        assert not ({undirected(seq(r[0])) for r in train} & {undirected(seq(r[0])) for r in held})
        x = np.vstack([r[-2] for r in train])
        labels = np.concatenate([r[-1] for r in train])
        use = np.ptp(x,axis=0)>1.e-7
        m = ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=3,
                                 random_state=31187,n_jobs=1,class_weight='balanced')
        m.fit(x[:,use],labels)
        sizes.append(len(held))
        for y,d,x,ok,coords,_,_ in held:
            prob = m.predict_proba(x[:,use])
            prob[~ok] = 0.
            a = d['prior']
            xx,delta,confidence = features(d,points[m.classes_],prob)
            j = d['t'].searchsorted(y[1:,0],side='right')-1
            take = (j>=0)&(y[1:,0]-d['t'][j]<=.501)&np.isfinite(a[j]).all(1)&(confidence[j]>0.)
            ix = j[take]
            if not len(ix):continue
            pos = a[ix,0]+1j*a[ix,1]
            dest = coords[1:,0]+1j*coords[1:,1]
            err = abs((pos-dest[take])[:,None]+delta[ix,None]*FRACTIONS)
            results.append((xx[ix],objective(err)))
    meta = dict(held_counts=sizes,routes=len({undirected(seq(r[0])) for r in rows}),
                records_with_proposals=len(results),markers=sum(len(r[0]) for r in results))
    return results,meta


def signature():
    return {k:checksum(HERE/k) for k in ('gate.py','motion.py','confidence.py','TRUST.md','validation.json',
                                        'training_lock.json','validation_lock.json')}


def train():
    verify(HERE/'gate_lock.json',signature())
    meta = {}
    rows = []
    for yr in YEARS:
        a,b = examples(yr)
        meta[yr] = b
        rows.extend(a)
        print(yr,b,flush=True)
    x = np.vstack([r[0] for r in rows])
    z = np.vstack([r[1] for r in rows])
    weights = np.concatenate([np.full(r[1].size,1./np.sqrt(len(r[1]))) for r in rows])
    # By centering each row, the regressor targets differences between alternatives.
    y = (z-z.mean(1,keepdims=True)).ravel()
    x = x.reshape(-1,x.shape[2])
    model = ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,max_depth=8,
                                n_jobs=1,random_state=30241)
    model.fit(x,y,sample_weight=weights)
    w = pack(model)
    error = float(np.max(abs(infer(x,w)-model.predict(x))))
    if error>1.e-10:raise ValueError('Export mismatch')
    path = HERE/'gate.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            for k,v in w.items():np.testing.assert_array_equal(f[k],v)
    else:np.savez_compressed(path,**w)
    verify(HERE/'gate_fit.json',dict(groups=meta,features=x.shape[1],candidates=len(x),
                                     sha256=checksum(path),max_export_error=error))


if __name__=='__main__':
    train()
