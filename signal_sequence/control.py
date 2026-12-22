"""Compare signal landmarks, carry recent votes forward, and limit display motion."""
import numpy as np
from aihub71420.glide import cap

LAGS=np.array([0,2,4,6,8,10])


def history(s,v,r):
    n=len(s)
    z=s[:,0]+1j*s[:,1]
    if not np.isfinite(s).all() or v.shape!=(n,) or not np.isfinite(v).all():
        raise ValueError('Invalid display')
    f=s[:,2]
    i=np.arange(n)
    start=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],i,0))
    k=i[:,None]-LAGS
    good=k>=start[:,None]
    k=k.clip(0)
    valid=good[:,:,None]&r['valid'][k]
    scores=np.where(valid,r['score'][k],0.)
    # Include the best landmark per recent instant as a second source of candidates.
    m=np.cumsum(v)
    shift=m[:,None]-m[k]
    propagated=r['z'][k]+shift[:,:,None]
    ix=scores.argmax(2)
    prior=np.take_along_axis(propagated,ix[:,:,None],2)[:,:,0]
    high=scores.max(2)
    points=np.c_[r['z'],prior[:,1:]]
    seeds=np.c_[r['score'],high[:,1:]]
    return dict(base=z,start=start,points=points,seeds=seeds,scores=scores,propagated=propagated,
                high=high,prior=prior)


def evidence(a):
    p=a['points']
    scores=a['scores']
    dist=abs(p[:,:,None,None]-a['propagated'][:,None])
    # A single instant contributes at most one matching landmark, even in a dense room.
    near=np.exp(-.5*(dist/3.2)**2)
    votes=(near*scores[:,None]).max(3)
    decay=np.exp(-LAGS/7.)
    norm=(a['high']>0)@decay
    support=(votes@decay)/norm[:,None].clip(1.)
    ref=abs(a['base'][:,None,None]-a['propagated'])
    baseline=(np.exp(-.5*(ref/3.2)**2)*scores).max(2)@decay/norm.clip(1.)
    strength=(.65*support+.35*a['seeds'])*(a['seeds']>0.)
    i=np.arange(len(p))
    j=strength.argmax(1)
    goal=p[i,j]
    value=strength[i,j]
    agree=(votes[i,j]>.42).sum(1)
    rival=np.max(np.where(abs(p-goal[:,None])>6.,strength,0.),1)
    return dict(goal=goal,conf=value,agreement=agree,edge=value-rival,improve=value-baseline,
                recent=votes[i,j,0],distance=abs(goal-a['base']))


def follow(s,v,target,use,blend=.7,limit=8.,hold=4):
    out=s.copy()
    pos=None
    left=0
    target_now=0j
    for i,row in enumerate(s):
        base=complex(*row[:2])
        if i==0 or row[2]!=s[i-1,2]:
            left=0
        elif use[i]:
            target_now=target[i]
            left=hold
        elif left:
            target_now+=v[i]
        dest=base
        if left:
            dest+=cap(target_now-base,limit)*blend*min(1.,left/2.)
            left-=1
        pos=base if pos is None else pos+cap(dest-pos,1.5)
        out[i,:2]=pos.real,pos.imag
    return out


def solve(s,v,r):
    a=history(s,v,r)
    b=evidence(a)
    close=(b['distance']<=20.)&(b['distance']>=1.)
    trusted=(b['conf']>=.60)&(b['edge']>.19)&(b['agreement']>=2)&(b['recent']>.3)
    use=close&trusted&(b['improve']>.14)
    strict=use&(b['agreement']>=3)&(b['conf']>.74)&(b['edge']>.36)
    target=b['goal']
    views=dict(baseline=s,
        single=follow(s,v,a['prior'][:,0],a['high'][:,0]>.72,hold=2),
        consensus=follow(s,v,target,use),
        strict=follow(s,v,target,strict),
        far=follow(s,v,target,strict&(b['distance']>6.),blend=1.,limit=14.,hold=8))
    return views,dict(b,trust=use,strict=strict,first=a['prior'][:,0],peak=a['high'][:,0])
