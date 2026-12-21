"""Build reference distances only after splitting sessions and people."""
from zipfile import ZipFile
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np
import fetch
import motion

def records(split):
    with ZipFile(fetch.ARCHIVE) as z:
        for i,n in fetch.select(z,split):
            data=np.load(fetch.CACHE/'local'/f'{i}.npy',allow_pickle=False)
            yield tuple(n.split('/')[2:4]),data

def leakage_check(splits):
    seen=set()
    for split in splits:
        local=set()
        for _,data in records(split):
            x=data[:,1:7].astype('<f4')
            local.add(sha256(x.tobytes()).digest())
            for i in range(0,len(x)-800,800):
                local.add(sha256(x[i:i+800].tobytes()).digest())
        if seen & local:raise ValueError('Shared session or IMU block across splits')
        seen.update(local)

def targets(t,xy,ends):
    # Distances of consecutive 0.5 s chords. The reference at each boundary is the
    # most recent *supplied* frame at or before the boundary, up to 20 ms old.
    ok=np.isfinite(xy).all(1)
    tm=t[ok]
    boundaries=ends[:,None]+np.asarray([-1.,-.5,0.])
    idx=np.searchsorted(tm,boundaries,side='right')-1
    valid=np.all((idx>=0)&(boundaries-tm[idx] <= .0200001),axis=1)
    pos=xy[ok][idx]
    y=motion.norm(np.diff(pos,axis=1)).sum(1)
    return y.astype(np.float32),valid,pos

def load(split,oversample=True):
    X=[];Y=[];sessions=[]
    step=.5 if split=='train' and oversample else 1.
    for (placement,pace),d in records(split):
        t=d[:,0]
        end=np.arange(1.,np.floor(t[-1]/step)*step+.01,step)
        # Labels are computed independently. Only the six phone axes enter the model.
        x,valid=motion.bins(t,d[:,1:7],end)
        y,gt,pos=targets(t,d[:,7:9],end)
        if not gt.all():raise ValueError('Missing reference at a scored instant')
        if not valid.all():raise ValueError('Missing IMU interval. Do not silently omit')
        X.append(motion.signals(x))
        Y.append(y)
        sessions.append(dict(placement=placement,pace=pace,pos=pos,t_s=t[-1],n=len(y)))
    return np.concatenate(X),np.concatenate(Y),sessions

def rounded(obj):
    if isinstance(obj,dict):return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [rounded(v) for v in obj]
    if isinstance(obj,(float,np.floating)):return round(float(obj),6)
    if isinstance(obj,np.integer):return int(obj)
    return obj

def metrics(y,p):
    err=np.abs(y-p)
    return dict(n=len(y),mae_m=err.mean(),rmse_m=np.sqrt(((y-p)**2).mean()),
                bias_m=(p-y).mean(),p90_m=np.percentile(err,90),
                within_015m=(err<=.15).mean(),within_025m=(err<=.25).mean())

def checks(split):
    # Regression for streaming causality, future corruption and rigid reorientation.
    _,d=next(records(split))
    t=d[:,0];u=d[:,1:7]
    ends=np.arange(1,12,dtype=float)
    x,valid=motion.bins(t,u,ends)
    assert valid.all()
    for j,sec in enumerate(ends):
        prefix=t<=sec
        chunk,ok=motion.bins(t[prefix],u[prefix],[sec])
        assert ok.all() and np.array_equal(x[j],chunk[0])
    a=.92
    R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    rotated=u.reshape(-1,2,3)@R
    r,_=motion.bins(t,rotated.reshape(-1,6),ends)
    np.testing.assert_allclose(motion.signals(x),motion.signals(r),atol=3e-5)
    hole=(t<4.7)|(t>4.8)
    _,ok=motion.bins(t[hole],u[hole],ends)
    assert not ok[4] and not ok[5] and ok[6]
    # Label sanity check independent of the archive.
    times=np.arange(101)*.01
    y,mask,_=targets(times,np.c_[3*times,4*times],np.asarray([1.]))
    assert mask[0] and y[0]==5.
