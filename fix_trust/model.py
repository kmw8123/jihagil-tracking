"""A causal estimate of GNSS discrepancy, independent of validation markers."""
import numpy as np
from heading_drift.arbiter import infer
from motion_bank.model import map_gap

LIMIT=20.


def features(t,gps,v,ref,level,index):
    if gps.shape!=(len(t),3) or len(v)!=len(t) or len(level)!=len(t) or not np.isfinite(v).all():
        raise ValueError('Inconsistent motion inputs')
    i=np.flatnonzero(np.isfinite(gps).all(1)&(gps[:,2]>0.)&(gps[:,2]<=50.))
    a,b,r=gps[i].T
    z=a+1j*b
    clocks=t[i]
    distance=np.cumsum(abs(v))[i]
    walk=np.cumsum(v)[i]
    l=level[i]
    gap=map_gap(index,l,z)
    from_start=abs(z-ref)
    columns=[r,gap,gap/np.maximum(3.,r),np.maximum(0.,from_start-distance),
             abs(z-ref-walk)/np.maximum(5.,distance),abs(v[i])]
    # At most one location report in each completed 0.5 s slot.
    for seconds in (4,12,30):
        k=np.arange(len(i))[:,None]-np.arange(1,2*seconds+1)
        j=k.clip(0)
        dt=clocks[:,None]-clocks[j]
        active=(k>=0)&(dt<=seconds)&(l[:,None]==l[j])
        n=active.sum(1)
        def avg(x):
            return np.where(active,x,0.).sum(1)/np.maximum(1,n)
        delta=z[:,None]-z[j]
        offset=delta-(walk[:,None]-walk[j])
        path=distance[:,None]-distance[j]
        columns.extend([n,avg(dt),avg(r[j]),avg(abs(r[j]-r[:,None])),
              avg(abs(delta)<.10),avg(abs(delta)),avg(abs(delta)/np.maximum(dt,.5)),
              avg(abs(offset)),abs(avg(offset)),avg(abs(offset)/np.maximum(5.,r[j])),
              avg(np.maximum(0.,abs(delta)-path)),avg(path),avg(gap[j])])
    x=np.column_stack(columns)
    if not np.isfinite(x).all():raise ValueError('Invalid GNSS features')
    return i,x.astype('f4')


def predict(t,gps,v,ref,level,index,model):
    i,x=features(t,gps,v,ref,level,index)
    err=np.expm1(infer(x,model))
    out=np.full(gps.shape,np.nan)
    out[i]=gps[i]
    out[i,2]=np.maximum(err,out[i,2])
    out[i[err>LIMIT]]=np.nan
    return out,i,err
