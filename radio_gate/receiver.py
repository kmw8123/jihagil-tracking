"""Half-second reception confidence. No session flags or packet identities."""
import numpy as np
from . import check


def signals(t,pulse):
    n=len(t)
    check(n>0 and t.shape==(n,) and np.isfinite(t).all() and np.all(np.diff(t)>0)
          and pulse.shape==(n,2) and pulse.dtype==bool,'Receiver input')
    i=np.arange(n)
    begin=np.maximum.accumulate(np.where(np.r_[True,abs(np.diff(t)-.5)>1.e-6],i,0))
    hit=pulse.any(1)
    last=np.maximum.accumulate(np.where(hit,i,-1))
    age=np.where(last>=begin,np.minimum(20.,.5*(i-last)),20.)
    total=np.r_[0,np.cumsum(hit)]
    recent=total[i+1]-total[np.maximum(begin,i-9)]
    count=total[i+1]-total[np.maximum(begin,i-39)]
    trust=np.maximum(np.clip(1.-age/5.,0.,1.),np.clip((count-1)/3.,0.,1.)*np.clip((20.-age)/10.,0.,1.))
    scale=np.where(i-begin<10,0.,1.-trust)
    return dict(age=age,recent=recent,count=count,trust=trust,scale=scale)
