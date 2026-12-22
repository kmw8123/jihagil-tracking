"""Short causal turns of the estimated walking direction, independent of display target."""
import numpy as np


def heading(v):
    v=np.asarray(v,complex)
    if not len(v) or v.ndim!=1 or not np.all(np.isfinite(v)):
        raise ValueError('Expected a nonempty stream of finite steps')
    path=np.r_[0j,np.cumsum(v)]
    walk=np.r_[0.,np.cumsum(abs(v))]
    i=np.arange(1,len(v)+1)
    j=np.maximum(i-3,0)
    k=np.maximum(i-6,0)
    prev=path[j]-path[k]
    now=path[i]-path[j]
    valid=((i>=6)&(abs(prev)>=.6)&(abs(now)>=.6)&
           (abs(prev)>.65*(walk[j]-walk[k]))&(abs(now)>.65*(walk[i]-walk[j])))
    mark=valid&(abs(np.angle(now*prev.conj()))>=np.pi/4)
    age=i-np.maximum.accumulate(np.where(mark,i,-1000))
    return age,now
