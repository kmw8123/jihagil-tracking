"""Agreement over three disjoint epochs of motion-aligned top map proposals."""
import numpy as np
from .coast import limit


def votes(z,q):
    # Left padding with zero-weight votes keeps the first 11 estimates causal.
    window=np.lib.stride_tricks.sliding_window_view
    a=window(np.pad(z,(11,0)),12)
    p=window(np.pad(q,(11,0)),12)
    dist=abs(a[:,:,None]-a[:,None,:])
    near=(dist<=3.)&(p[:,None,:]>=.4)
    agree=(near.reshape(len(a),12,3,4).sum(-1)>=2).all(-1)
    w=near*p[:,None,:].astype(float)**2
    support=w.sum(-1)
    mass=np.where(agree&(p>=.4),support,0.)
    i=np.arange(len(a))
    j=mass.argmax(1)
    best=mass[i,j]
    far=np.where((dist[i,j]>=6.)&(p>=.4),support,0).max(1)
    center=(w[i,j]*a).sum(1)/np.maximum(1.e-10,best)
    return center,(best>0)&(far<.8*best)


def proposals(view,v,z,q):
    n=len(view)
    if (view.shape!=(n,3) or v.shape!=(n,) or q.shape!=z.shape or q.shape!=((n+1)//2,8)
            or n<1 or not all(np.isfinite(a).all() for a in (view,v,z,q)) or (q<0).any() or (q>1).any()):
        raise ValueError('Invalid input')
    u=v.cumsum()
    i=np.arange(len(z))
    j=q.argmax(1)
    target,ok=votes(z[i,j]-u[::2],q[i,j])
    tick=np.arange(n)
    floor_change=np.r_[True,np.diff(view[:,2])!=0.]
    length=tick-np.maximum.accumulate(np.where(floor_change,tick,0))
    ok&=length[::2]>=22
    return u,target,ok,floor_change


def predict(view,v,z,q):
    u,target,ok,change=proposals(view,v,z,q)
    p=view[:,0]+1j*view[:,1]
    out=view.copy()
    pos=p[0]
    shift=0j
    sync=-100
    fix=0j
    requests=0
    for t,baseline in enumerate(p):
        if change[t]:
            sync=-100
            shift=0j
        if t%2==0 and ok[t//2]:
            fix=target[t//2]
            if abs(fix+u[t]-baseline)>=5.:
                sync=t
                requests+=1
            else:
                sync=-100
        d=min(1.,max(0.,(16.-(t-sync))/8.))
        desired=d*limit(fix+u[t]-baseline,12.)
        shift+=limit(desired-shift,.75)
        pos+=limit(baseline+shift-pos,1.5)
        out[t,:2]=pos.real,pos.imag
    return out,int(ok.sum()),requests
