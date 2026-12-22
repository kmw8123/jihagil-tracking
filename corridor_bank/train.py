"""Fit the scorer to real training markers, never interpolated labels."""
import numpy as np
from route_vote.audit import clock
from vertical_stride.fit import observations as inertial
from vertical_stride.guard import apply_guard
from vertical_stride.stream import load_config
from .crossfit import (train_fixes,YEARS,load,motion_file,destination,folds,lock as cross_lock)
from .prepare import HERE,ROOT,checksum,verify
from .hypotheses import collect,output
from .network import train,infer


def examples(yr):
    marks=list(train_fixes(yr))
    groups=folds(marks)
    for j,y in enumerate(marks):
        held=load(destination(yr,j))
        if groups[j]!=held['s']:raise ValueError('Cross-fit mismatch')
        d=load(motion_file(yr,j))
        o=inertial((yr,'train',j),d)
        d['v']=apply_guard(o,d['v'],*load_config())
        i=d['t'].searchsorted(y[1:,0],side='right')-1
        valid=(i>=0)&(y[1:,0]-d['t'][i]<=.501)&np.isfinite(d['prior'][i]).all(1)
        valid&=d['prior'][i,2]==y[1:,3]
        if not valid.any():continue
        i,truth=clock(d,np.vstack([y[0],y[1:][valid]]))
        offset=0
        for idx,(z,mask,x) in collect(d,held['pts'],held['p'].astype(float),i):
            good=mask.any(1)
            true=truth[offset:offset+len(idx)]
            offset+=len(idx)
            if good.any():yield x[good],mask[good],abs(z[good]-true[good,None])


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/crossfit.json','corridor_bank/crossfit_lock.json',
           'corridor_bank/NET.md','corridor_bank/train.py','corridor_bank/network.py',
           'corridor_bank/hypotheses.py','vertical_stride/training.json','vertical_stride/guard.json')}


def main():
    verify(HERE/'crossfit_lock.json',cross_lock())
    verify(HERE/'train_lock.json',lock())
    counts={};rows=[]
    for yr in YEARS:
        data=list(examples(yr))
        counts[yr]=sum(len(a[0]) for a in data)
        print(yr,counts[yr],flush=True)
        rows.extend(data)
    x,mask,err=(np.concatenate(col) for col in zip(*rows))
    net,curve=train(x,mask,err)
    dst=HERE/'model.npz'
    if dst.exists():
        original=load(dst)
        for k,v in net.items():np.testing.assert_array_equal(original[k],v)
    else:np.savez_compressed(dst,**net)
    w=infer(x,mask,load(dst))
    np.testing.assert_allclose(w.sum(1),1.,atol=1.e-6)
    best=err[np.arange(len(x)),w.argmax(1)]
    result=dict(marks=len(x),available=int((mask&(err<=5.)).any(1).sum()),per_site=counts,
          features=x.shape[2],hidden=net['bias'].size,valid_hypotheses=int(mask.sum()),curve=curve,
          training_choice_only=int((best<=5.).sum()),hash=checksum(dst))
    print(result,flush=True)
    verify(HERE/'training.json',result)


if __name__=='__main__':main()
