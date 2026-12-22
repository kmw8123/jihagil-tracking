"""Train a fusion MLP from cross-fitted positions on training routes only."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from corridor_bank.train import (train_fixes,folds,load,destination,motion_file,
    inertial,apply_guard,load_config,clock,YEARS,train)
from causal_audit.isolated import isolated
from .prepare import HERE,ROOT,checksum,verify
from .attention import evidence,batch


def data(yr):
    marks=list(train_fixes(yr))
    groups=folds(marks)
    rows=[]
    for j,y in enumerate(marks):
        held=load(destination(yr,j))
        if groups[j]!=held['s']:raise ValueError('Cross-fit mismatch')
        d=load(motion_file(yr,j))
        o=inertial((yr,'train',j),d)
        d['v']=apply_guard(o,d['v'],*load_config())
        idx=d['t'].searchsorted(y[1:,0],side='right')-1
        valid=(idx>=0)&(y[1:,0]-d['t'][idx]<=.501)&np.isfinite(d['prior'][idx]).all(1)
        valid&=d['prior'][idx,2]==y[1:,3]
        if not valid.any():continue
        i,truth=clock(d,np.vstack([y[0],y[1:][valid]]))
        pts,p=held['pts'],held['p'].astype(float)
        level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
        z=isolated(d,pts,p)
        centers,mask,x=batch(z,d['v'],level,evidence(pts,p,level),i)
        rows.append((x,mask,abs(centers-truth[:,None])))
    print(yr,len(marks),len(rows),sum(len(r[0]) for r in rows),flush=True)
    return tuple(np.concatenate(col) for col in zip(*rows))


def lock():
    return {k:checksum(ROOT/k) for k in ('gap_control/attention.py','gap_control/fit.py',
        'corridor_bank/crossfit.json','corridor_bank/crossfit_lock.json','corridor_bank/train.py',
        'corridor_bank/network.py','causal_audit/isolated.py','vertical_stride/guard.json')}


if __name__=='__main__':
    verify(HERE/'fit_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(data,YEARS))
    counts={yr:len(a[0]) for yr,a in zip(YEARS,rows,strict=True)}
    x,mask,err=(np.concatenate(col) for col in zip(*rows))
    net,curve=train(x,mask,err)
    dst=HERE/'model.npz'
    if dst.exists():
        saved=load(dst)
        for k,v in net.items():np.testing.assert_array_equal(saved[k],v)
    else:np.savez_compressed(dst,**net)
    r=dict(marks=len(x),per_site=counts,hidden=net['bias'].size,features=x.shape[2],
           candidates=int(mask.sum()),curve=curve,hash=checksum(dst))
    print(r)
    verify(HERE/'training.json',r)
