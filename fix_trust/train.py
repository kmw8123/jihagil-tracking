"""Fit the GNSS radius model with training sessions, known start excluded."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from recovery.refresh import deduplicate
from heading_drift.arbiter import pack,infer
from motion_bank.prepare import (ROOT,YEARS,N,VAL,motion_file,load,save,geo,xy,train_fixes,
                                 verify,checksum,PRIVATE)
from motion_bank.model import atlas
from signal_match.train import source
from .model import features

HERE=Path(__file__).resolve().parent


def fixes(job,d):
    with np.load(source(job),allow_pickle=False) as f:
        r=deduplicate(f['GNSS'],d['t'],d['start'][0])
    q=np.full((len(d['t']),3),np.nan)
    j=d['t'].searchsorted(r[:,0])
    q[j]=np.c_[xy(r,d['origin']),r[:,3]]
    return q,j,r[:,0]


def labels(d,y,raw,idx,stamp,i):
    # Compare to the first subsequent marker. No interpolation of coordinates.
    received=stamp[np.searchsorted(idx,i)]
    j=np.searchsorted(y[:,0],received)
    j=j.clip(1,len(y)-1)
    valid=(received>y[0,0])&(y[j,0]-received<=1.5)&(d['t'][i]<=y[j,0])
    ids=j[valid]
    err=np.linalg.norm(raw[i[valid],:2]-xy(y[ids],d['origin']),axis=1)
    weight=1./np.bincount(ids)[ids]
    return valid,err,weight


def data(yr):
    index=atlas(geo(yr)[0])
    for h,y in enumerate(train_fixes(yr)):
        d=load(motion_file(yr,h))
        raw,j,s=fixes((yr,'train',h),d)
        i,x=features(d['t'],raw,d['v'],d['ref'].item(),d['prior'][:,2],index)
        which,e,w=labels(d,y,raw,j,s,i)
        if len(e):yield x[which],np.log1p(e.clip(0,80)),w


def signature():
    return {f:checksum(ROOT/f) for f in ('fix_trust/PLAN.md','fix_trust/model.py','fix_trust/train.py',
            'motion_bank/prepare_lock.json','motion_bank/model.py','heading_drift/arbiter.py',
            'recovery/refresh.py')}


def main():
    verify(HERE/'train_lock.json',signature())
    stats={}
    sets=[]
    for yr in YEARS:
        rows=list(data(yr))
        stats[yr]=dict(total=N[yr],contributing=len(rows),pairs=sum(len(z[0]) for z in rows),
                       references=round(sum(z[2].sum() for z in rows)))
        sets.extend(rows)
        print(yr,stats[yr],flush=True)
    x,y,w=(np.concatenate(z) for z in zip(*sets))
    tree=ExtraTreesRegressor(n_estimators=96,max_depth=8,min_samples_leaf=8,random_state=8321,
                             n_jobs=1)
    tree.fit(x,y,sample_weight=w)
    model=pack(tree)
    np.testing.assert_allclose(infer(x,model),tree.predict(x),atol=1e-10,rtol=0.)
    dest=HERE/'trust.npz'
    if dest.exists():
        q=load(dest)
        for k,v in model.items():np.testing.assert_array_equal(q[k],v)
    else:np.savez_compressed(dest,**model)
    verify(HERE/'training.json',dict(sites=stats,examples=len(x),width=x.shape[1],
                                    weights=checksum(dest)))


if __name__=='__main__':main()
