"""Causal multi-candidate agreement under recent relative motion."""
import numpy as np
from . import policy


def centers(s,v,obs,only_one=False):
    checked=policy.matched(s,v,obs)
    u=v.cumsum()[::2,None]
    scores=obs['score'].astype(float)
    shifts=obs['z']-u
    if only_one:
        best=scores.argmax(1)[:,None]
        scores=np.take_along_axis(scores,best,1)
        shifts=np.take_along_axis(shifts,best,1)
    now=np.arange(len(u))
    dt=np.arange(13)
    times=now[:,None]-dt
    good=(2*times>=checked['start'][::2,None])&checked['ok'][::2,None]
    k=times.clip(0)
    offsets=shifts[k]
    history=scores[k]*good[:,:,None]
    # Neighboring candidates at a single second share the same observations.
    # Count the most persuasive vote only once for each proposed center.
    d=abs(shifts[:,:,None,None]-offsets[:,None,:,:])
    weights=(d<=3.)*(1.-np.minimum(d,3.)**2/16.)*history[:,None,:,:]**2
    winner=weights.argmax(axis=-1)
    take=np.arange(len(u))[:,None,None],np.arange(len(dt))[None,None,:],winner
    strength=weights.max(axis=-1)*(.90**dt)
    mass=strength.sum(axis=-1)
    points=(strength*offsets[take]).sum(axis=-1)/mass.clip(1.e-9)+u
    votes=((history[take]>=.4)&(strength>0.)).sum(axis=-1)
    rating=scores*mass
    valid=votes>=3
    leader=np.where(valid,rating,0.).argmax(axis=1)
    j=now,leader
    rival=np.where(abs(points-points[j][:,None])>=6.,rating,0.).max(axis=1)
    ok=valid[j]&(rating[j]>1.25*rival)
    return dict(z=points[j],quality=scores[j]*ok,ok=checked['ok'],start=checked['start'])


def display(s,v,c,threshold,careful,seconds):
    x=policy.xy(s)
    a=np.arange(len(x))
    valid=c['ok']
    on=np.zeros(len(x),bool)
    gap=abs(c['z']-x[::2])
    on[::2]=(c['quality']>=threshold)&(gap>=1.)&valid[::2]&(a[::2]>c['start'][::2])
    if careful:
        on[::2]&=gap<=18.
    last=np.maximum.accumulate(np.where(on,a,-1))
    lag=a-last
    active=(last>=c['start'])&(lag<seconds*4)&valid
    j=last.clip(0)
    u=v.cumsum()
    offset=np.where(active,c['z'][j//2]+u-u[j]-x,0j)
    w=.45 if careful else .90
    cap=5. if careful else 35.
    shift=offset*np.minimum(1.,cap/np.maximum(abs(offset),1.e-8))*w*np.clip(2.-lag/(seconds*2.),0.,1.)
    return follow(s,c['start'],valid,shift),on


def follow(s,start,valid,shift):
    out=s.copy()
    base=policy.xy(s)
    pos=delta=0j
    prev=None
    for i in range(len(s)):
        if not valid[i]:
            delta=0j
            continue
        if prev is None:
            pos=base[i]
            prev=i
            continue
        if start[i]==i:
            delta=0j
        correction=shift[i]-delta
        delta+=correction*min(.30,1.15/max(abs(correction),1.e-8))
        step=base[i]+delta-pos
        pos+=step*min(1.,1.5*(i-prev)/max(abs(step),1.e-8))
        out[i,:2]=pos.real,pos.imag
        prev=i
    return out


def compare(s,v,obs,careful):
    views={'baseline':s}
    active={}
    all_votes=centers(s,v,obs)
    for key,level,hold in [('main',.70,6),('strict',.80,6),('open',.50,6),
                           ('single',.70,6),('long',.70,12)]:
        c=centers(s,v,obs,True) if key=='single' else all_votes
        views[key],active[key]=display(s,v,c,level,careful,hold)
    return views,active
