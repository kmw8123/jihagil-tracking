"""Thirty seconds of motion-aligned position evidence. Only the local candidate is needed."""
import numpy as np
from motion_bank.model import LAG


def isolated(d,pts,p,chosen=None,*,mask="positive"):
    """Variant of walking_signal.local at ca232c4. Filter candidate seeds as well as weights."""
    path=d['prior']
    n=len(path)
    if p.shape!=(n,len(pts)) or len(pts)<3 or not np.isfinite(p).all():
        raise ValueError('Signal geometry')
    if len(d['v'])!=n or not np.isfinite(d['v']).all():raise ValueError('Motion')
    level=path[:,2]
    valid=np.isfinite(path).all(1)
    base=np.where(valid,path[:,0]+1j*path[:,1],0j)
    reset=~valid|np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    start=np.maximum.accumulate(np.where(reset,np.arange(n),0))
    q=p*(level[:,None]==pts[:,2])*valid[:,None]
    top=np.argsort(-q,axis=1,kind='stable')[:,:3]
    z=(pts[:,0]+1j*pts[:,1])[top]
    wt=np.take_along_axis(q,top,axis=1)
    change=np.r_[True,np.max(abs(np.diff(q,axis=0)),axis=1)>1.e-7]
    stamp=np.maximum.accumulate(np.where(change|reset,np.arange(n),0))
    cum=np.cumsum(d['v'])
    walk=np.cumsum(abs(d['v']))
    temporal=np.exp(-LAG/40.)
    def chunk(i):
        j=i[:,None]-LAG
        active=j>=start[i,None]
        j=j.clip(0)
        tag=stamp[j]
        active[:,1:] &= tag[:,1:]!=tag[:,:-1]
        loc=z[j]+(cum[i,None]-cum[j])[:,:,None]
        sigma=3.2+.18*(walk[i,None]-walk[j])
        w=wt[j]*active[:,:,None]
        a=base[i]
        seeds=np.column_stack([a,loc.reshape(len(i),-1)])
        def support(x):
            u=abs(x[:,:,None,None]-loc[:,None])/sigma[:,None,:,None]
            return (np.exp(-.5*u**2)*w[:,None]).sum(-1)
        prior=.18+.82/(1.+(abs(seeds-a[:,None])/9.)**2)
        score=prior*(support(seeds)*temporal).sum(-1)
        if mask=='positive':
            eligible=w>0.
        elif mask=='reset':
            eligible=np.broadcast_to((i[:,None]-LAG>=start[i,None])[:,:,None],w.shape)
        elif mask=='baseline':
            eligible=np.ones_like(w,bool)
        else:
            raise ValueError(mask)
        score[:,1:]=np.where(eligible.reshape(len(i),-1),score[:,1:],-np.inf)
        best=np.argmax(score,axis=1)
        center=seeds[np.arange(len(i)),best]
        dist=abs(center[:,None,None]-loc)/sigma[:,:,None]
        weights=w*temporal[None,:,None]*np.exp(-.5*dist**2)
        total=weights.sum((1,2))
        mean=(weights*loc).sum((1,2))/np.maximum(1.e-10,total)
        score=support(mean[:,None])[:,0]
        hits=(score>.035).sum(-1)
        ready=(total>1.e-6)&(hits>=2)&(score[:,:4].max(1)>.035)&((abs(mean-a)<=10.)|(hits>=3))
        return np.where(ready,mean,a)
    if chosen is None:chosen=np.arange(n)
    return np.concatenate([chunk(chosen[j:j+128]) for j in range(0,len(chosen),128)])
