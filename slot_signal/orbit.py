"""Short radio clusters and a local inertial heading estimated from their recent shifts."""
import numpy as np
from route_vote.audit import state,history


def missing(valid):
    age=np.cumsum(np.r_[0,np.asarray(valid,int)])
    i=np.arange(1,len(age))
    return (i>=8)&(age[i]==age[(i-8).clip(0)])


def centers(path,v,pts,prob):
    s=state(dict(prior=path,v=v),pts,prob,6)
    # Support only fresh updates from the same floor, retaining an anchor for up to 3 seconds.
    i=np.arange(len(v))
    lags=np.array([0,2,4,6])
    loc,w,_,dist,_=history(s,i,lags)
    def part(loc,w,dist):
        n=len(w)
        z=loc.reshape(n,-1)
        age=w*np.exp(-lags/3.)[None,:,None]
        sigma=3.5+.25*dist
        ratio=abs(z[:,:,None,None]-loc[:,None])/sigma[:,None,:,None]
        mass=(np.exp(-.5*ratio**2)*age[:,None]).sum((2,3))
        best=np.where(w.reshape(n,-1)>0,mass,-1).argmax(1)
        stop=z[np.arange(n),best]
        kernel=age*np.exp(-.5*(abs(stop[:,None,None]-loc)/sigma[:,:,None])**2)
        total=kernel.sum((1,2))
        center=(loc*kernel).sum((1,2))/np.maximum(total,1.e-9)
        return center,total
    a,b=zip(*(part(loc[j:j+192],w[j:j+192],dist[j:j+192]) for j in range(0,len(v),192)))
    return np.concatenate(a),np.concatenate(b)>.035,s['start']


def turn(v,z,ok,start):
    # Fit a rotation with a recency-weighted sum of unit dot products.
    i=np.arange(len(v))
    cum=np.cumsum(v)
    j=(i-12).clip(0)
    step=cum-cum[j]
    seen=z-z[j]
    active=(i-12>=start)&ok&ok[j]&(abs(step)>2.)&(abs(seen)>2.)&(abs(seen)<18.)
    shift=seen*np.conj(step)
    unit=np.where(active,shift/np.maximum(abs(shift),1.e-8),0j)
    k=i[:,None]-np.arange(12)
    weights=(k>=start[:,None])*np.exp(-np.arange(12)/6.)
    delta=(unit[k.clip(0)]*weights).sum(1)
    count=(active[k.clip(0)]*weights).sum(1)
    valid=(count>=1.5)&(abs(delta)>.6*count)
    return np.where(valid,delta/np.maximum(abs(delta),1.e-8)*v,0j)


def alternatives(path,v,pts,p):
    z,ok,start=centers(path,np.zeros_like(v),pts,p)
    step=turn(v,z,ok,start)
    first=centers(path,step,pts,p)
    original=centers(path,v,pts,p)
    return {'free':(z,ok,np.zeros_like(v)),
            'turn':(first[0],first[1],step),
            'keep':(original[0],original[1],v)}
