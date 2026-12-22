"""Temporal clustering from only the current floor. No votes from repeated radio samples."""
import numpy as np
from .model import TIMES
from .audit import state,history


def dense(d,pts,p,chosen=None):
    if len(pts)<3 or p.shape!=(len(d['v']),len(pts)) or len(p)!=len(d['prior']):
        raise ValueError('Grid mismatch')
    if not np.isfinite(p).all() or not np.isfinite(d['v']).all() or np.any(p<0):
        raise ValueError('Bad observation')
    s=state(d,pts,p,6)
    def chunk(i):
        a=s['z'][i]
        loc,w,_,distance,_=history(s,i,TIMES)
        here=np.where(w>0,loc,a[:,None,None])
        seeds=np.column_stack([a,here[:,:4,:3].reshape(len(i),-1),
                  here[:,4:10:2,:2].reshape(len(i),-1),here[:,10::2,:1].reshape(len(i),-1)])
        sigma=3.+.15*distance
        time=np.exp(-TIMES/40.)
        def support(z):
            r=abs(z[:,:,None,None]-loc[:,None])/sigma[:,None,:,None]
            return (w[:,None]*np.exp(-.5*r*r)).sum(-1)
        bias=.18+.82/(1.+(abs(seeds-a[:,None])/9.)**2)
        best=np.argmax(bias*(support(seeds)*time).sum(-1),axis=1)
        target=seeds[np.arange(len(i)),best]
        r=abs(target[:,None,None]-loc)/sigma[:,:,None]
        local=w*time[None,:,None]*np.exp(-.5*r*r)
        weight=local.sum((1,2))
        mean=(local*loc).sum((1,2))/np.maximum(weight,1.e-10)
        mean=np.where(weight>1.e-6,mean,a)
        hits=support(mean[:,None])[:,0]>.035
        close=abs(mean-a)<=10.
        ready=(hits.sum(1)>=2)&hits[:,:4].any(1)&(close|(hits.sum(1)>=3))
        return mean,np.where(ready,mean,a)
    idx=np.arange(len(p)) if chosen is None else chosen
    return tuple(np.concatenate(x) for x in zip(*(chunk(idx[i:i+96]) for i in range(0,len(idx),96))))
