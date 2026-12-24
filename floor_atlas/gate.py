"""A causal change of floor after repeated votes, with hysteresis."""
import numpy as np
from . import check

OPTIONS=(.55,.7,.8,.9,.95,1.01)


def votes(r,model):
    n,f,d=r['x'].shape
    p=model(r['x'].reshape(-1,d)).reshape(n,f)
    check(np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'Invalid probability')
    return p


def infer(r,p,cut):
    n=len(r['base'])
    levels=r['levels']
    check(cut in OPTIONS and p.shape==((n+1)//2,len(levels)),'Invalid settings')
    base=r['base']
    out=base.copy()
    candidate=active=None
    count=miss=0
    winner=np.argmax(p,axis=1)
    for j,k in enumerate(winner):
        t=2*j
        q=levels[k]
        if 'x' in r and not r['x'][j,0,-1]:
            candidate=active=None
            count=miss=0
            if t:
                out[t:min(t+2,n)]=out[t-1]
            continue
        # Votes collected before an inertial transition must not carry over.
        if t and (base[t]!=base[t-1] or base[t-1]!=base[t-2]):
            active=candidate=None
            count=miss=0
        if active is not None and levels[active]==base[t]:
            active=None
            miss=0
        if t and q!=base[t] and p[j,k]>=cut:
            count=count+1 if candidate==k else 1
            candidate=k
            if count>=2:
                active=k
                miss=0
        else:
            candidate=None
            count=0
        if active is not None:
            miss=miss+1 if k!=active or p[j,k]<.45 else 0
            if miss>=3:
                active=None
                miss=0
            else:
                out[t]=levels[active]
                if t+1<n and base[t+1]==base[t]:
                    out[t+1]=levels[active]
    return out


def events(level):
    ok=np.isfinite(level)
    i=np.flatnonzero((level[1:]!=level[:-1])&ok[:-1]&ok[1:])+1
    return dict(switches=len(i),back10=sum(int((level[j]==level[max(0,j-20):j]).any()) for j in i))


def at(t,y):
    u=y[1:,0]
    j=t.searchsorted(u,side='right')-1
    good=(j>=0)&(u-t[j]<=.501)
    return j,good
