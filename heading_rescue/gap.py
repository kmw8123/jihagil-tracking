"""Keep a short radio gap from pulling the screen toward a disoriented prior."""
import numpy as np


def bridge(target,found,delta,gyro,start,*,coast=False):
    """Hold for up to eight seconds, optionally carry the most recent bearing for three."""
    n=len(target)
    i=np.arange(n)
    if not n or any(a.shape!=(n,) for a in (target,found,delta,gyro,start)):
        raise ValueError('Trajectory length')
    if (found.dtype.kind!='b' or start.dtype.kind not in 'ui' or np.any(start<0) or
        np.any(start>i) or not np.isfinite(gyro).all() or not np.isfinite(target[found]).all()
        or not np.isfinite(delta).all()):
        raise ValueError('Invalid trajectory')
    j=np.maximum.accumulate(np.where(found,i,-1))
    take=(j>=start)&(i-j<=16)
    extra=np.zeros(n,complex)
    if coast:
        assertive=found&(abs(delta)>.1)&(abs(gyro)>.1)
        k=np.maximum.accumulate(np.where(assertive,i,-1))
        agreement=delta*gyro.conj()
        angle=agreement/np.maximum(abs(agreement),1.e-10)
        extra=np.where((k>=start)&(i-k<=6)&~found&take,gyro*angle[k.clip(0)],0j)
    cum=np.cumsum(extra)
    z=target[j.clip(0)]+cum-cum[j.clip(0)]
    step=np.where(found,delta,extra)
    return np.where(take,z,0j),take,step


def versions(path,gyro,pts,p):
    from slot_signal.orbit import centers,turn
    free,ok,start=centers(path,np.zeros_like(gyro),pts,p)
    delta=turn(gyro,free,ok,start)
    target,use,_=centers(path,delta,pts,p)
    result={'immediate':(target,use,delta)}
    for k,coast in [('hold',False),('coast',True)]:
        result[k]=bridge(target,use,delta,gyro,start,coast=coast)
    return result
