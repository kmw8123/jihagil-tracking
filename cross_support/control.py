"""Correct a strict display only when past movement supports a present landmark."""
import numpy as np
from signal_sequence.control import follow
from signal_sequence.early import before


def top(a,n):
    z,q,ok=(a[k] for k in ('z','score','valid'))
    if (z.ndim!=2 or z.shape[0]!=n or z.shape[1]<1 or q.shape!=z.shape or
            ok.shape!=z.shape or ok.dtype!=bool or not np.isfinite(z).all() or
            not np.isfinite(q).all() or (q<0).any() or (q>1).any()):
        raise ValueError('Bad candidate stream')
    values=q*ok
    return z[np.arange(n),values.argmax(1)],values.max(1)


def evidence(s,v,landmark,alignment):
    n=len(s)
    if (not n or s.shape!=(n,3) or v.shape!=(n,) or not np.isfinite(s).all()
            or not np.isfinite(v).all()):
        raise ValueError('Bad display or increments')
    x=s[:,0]+1j*s[:,1]
    idx=np.arange(n)
    edge=before(s[:,2])
    u=v.cumsum()
    z,q=top(landmark,n)
    d,r=top(alignment,n)
    # Same phase of the half-second clock, at most one vote each second.
    hist=idx[:,None]-np.arange(10,121,2)
    past=hist>=edge[:,None]
    hist=hist.clip(0)
    projected=x[hist]+u[:,None]-u[hist]
    support=(past&(abs(projected-z[:,None])<=3.)).sum(1)
    k=idx[:,None]-np.arange(0,10,2)
    recent=k>=edge[:,None]
    k=k.clip(0)
    repeated=recent&(q[k]>=.6)&(abs(z[k]+u[:,None]-u[k]-z[:,None])<=3.)
    competing=recent&(r[k]>=.6)&(abs(d[k]+u[:,None]-u[k]-x[:,None])<=3.)
    gap=abs(z-x)
    now=(gap>=3.)&(gap<=18.)&(q>=.6)
    history=now&(support>=1)
    held=repeated.sum(1)>=2
    clear=~competing.any(1)
    return dict(goal=z,conf=q,route=d,quality=r,support=support,now=now,
                history=history,held=held,clear=clear,trust=history&held&clear)


def choose(s,v,landmark,alignment):
    d=evidence(s,v,landmark,alignment)
    a,b,c=d['history'],d['held'],d['clear']
    masks=dict(guard=d['trust'],now=d['now'],history=a,repeat=a&b,veto=a&c,
               no_history=d['now']&b&c,short=a,short_guard=d['trust'])
    views={'baseline':s}
    for name,use in masks.items():
        views[name]=follow(s,v,d['goal'],use,blend=.7,limit=8.,
                           hold=1 if name.startswith('short') else 4)
    return views,d
