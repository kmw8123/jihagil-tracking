"""Candidate utility learned at real training labels, grouped out-of-route probabilities."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from motion_bank.prepare import geo,cache
from signal_match.gate import folds
from signal_match.confidence import objective
from heading_drift.arbiter import pack,infer
from .prepare import (ROOT,HERE,YEARS,file,motion_file,train_fixes,load,verify,checksum,lock)
from .audit import clock
from .model import pool,NAMES,atlas


def rows(yr):
    index=atlas(geo(yr)[0])
    marks=list(train_fixes(yr))
    f=folds(marks)
    for i,y in enumerate(marks):
        d=load(motion_file(yr,i))
        a=load(file(yr,i))
        if a['fold']!=f[i]:raise ValueError('Wrong route fold')
        b=load(cache(yr,'train',i))
        t=d['t']
        j=t.searchsorted(y[1:,0],side='right')-1
        ok=(j>=0)&(y[1:,0]-t[j]<=.501)&np.isfinite(d['prior'][j]).all(1)
        ok &= d['prior'][j,2]==y[1:,3]
        if not ok.any():continue
        pos=np.vstack([y[0],y[1:][ok]])
        j,q=clock(d,pos)
        z,x=pool(d,a['pts'],a['prob'],b['pts_combined'],b['combined'],index,j)
        err=abs(z-q[:,None])
        useful=np.ptp(err,axis=1)>.01
        if not useful.any():continue
        loss=objective(err)
        yield x[useful],loss[useful],f[i],len(err)


def predict(x,model):
    return np.vstack([infer(u.reshape(-1,x.shape[2]),model).reshape(u.shape[:2])
                      for u in np.array_split(x,max(1,len(x)//64))])


def decisions(z,raw):
    i=np.arange(len(z))
    c=np.argmax(raw,axis=1)
    best=z[i,c]
    # Do not swap to a distant solution when the benefit is marginal.
    baseline=z[:,NAMES.index('prior')]
    gain=raw[i,c]-raw[:,NAMES.index('prior')]
    def around(v):
        u=np.exp((raw-raw.max(1)[:,None])/.12)
        u*=np.exp(-.5*(abs(z-v[:,None])/3.5)**2)
        return (u*z).sum(1)/u.sum(1)
    avg=around(best)
    limit=np.where(abs(best-baseline)>6.,.12,.025)
    return dict(isolated=baseline,rank=best,average=avg,
                selective=np.where(gain>limit,avg,baseline),
                joint=z[:,NAMES.index('track')],fresh=z[:,NAMES.index('fresh')])


def signature():
    return {k:checksum(ROOT/k) for k in ('route_vote/prepare_lock.json','route_vote/crossfit.json',
         'route_vote/audit.py','route_vote/model.py','route_vote/train.py','route_vote/FIT.md',
         'motion_bank/prepare.py','heading_drift/arbiter.py','signal_match/confidence.py')}


def main():
    verify(HERE/'prepare_lock.json',lock())
    verify(HERE/'fit_lock.json',signature())
    data=[]
    report={}
    for yr in YEARS:
        group=list(rows(yr))
        report[yr]=dict(records=len(group),all_same_floor=sum(n for x,l,g,n in group),
                        retained=sum(len(x) for x,l,g,n in group))
        print(yr,report[yr],flush=True)
        data.extend(group)
    x=np.concatenate([r[0] for r in data])
    y=np.concatenate([r[1] for r in data])
    weight=np.concatenate([np.full(len(r[0]),1./np.sqrt(len(r[0]))) for r in data])
    y=y-y.mean(axis=1,keepdims=True)
    flat=x.reshape(-1,x.shape[-1])
    if not np.isfinite(flat).all():raise ValueError('Bad features')
    trees=ExtraTreesRegressor(n_estimators=112,max_depth=8,min_samples_leaf=10,max_features=.5,
                              random_state=53219,n_jobs=1)
    trees.fit(flat,y.ravel(),sample_weight=np.repeat(weight,len(NAMES)))
    model=pack(trees)
    error=np.max(abs(predict(x,model).ravel()-trees.predict(flat)))
    if error>1.e-9:raise ValueError('Weight export')
    p=HERE/'model.npz'
    if p.exists():
        old=load(p)
        for k,v in model.items():np.testing.assert_array_equal(old[k],v)
    else:np.savez_compressed(p,**model)
    verify(HERE/'fit.json',dict(groups=report,weight_hash=checksum(p),markers=len(x),
        features=x.shape[-1],rows=len(flat),max_export_error=float(error)))
    print('training rows',flat.shape,error,flush=True)


if __name__=='__main__':main()
