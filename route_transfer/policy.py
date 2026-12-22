"""Causal position shifts from repeated independent grid queries."""
import numpy as np
from signal_sequence.early import before


def xy(s):
    return s[:,0]+1j*s[:,1]


def matched(s,v,obs):
    n=len(v)
    if s.shape!=(n,3) or not n or not np.isfinite(v).all():
        raise ValueError('Invalid observation')
    z,q=obs['z'],obs['score']
    if (q.shape!=z.shape or q.ndim!=2 or len(q)!=(n+1)//2 or not q.shape[1]
            or not np.isfinite(z).all() or not np.isfinite(q).all() or (q<0).any() or (q>1).any()):
        raise ValueError('Invalid grid candidates')
    valid=np.isfinite(s).all(1)
    position=xy(s)
    start=before(np.where(valid,s[:,2],np.nan))
    i=np.arange(n)
    u=v.cumsum()
    j=i//2
    winner=np.argmax(q,axis=1)
    top=winner[j]
    current=z[j,top]+u-u[2*j]
    fresh=(i%2==0)&valid
    high=q[j,top]*fresh
    k=i[:,None]-np.arange(0,11,2)
    legal=k>=start[:,None]
    k=k.clip(0)
    near=abs((current-u)[k]-(current-u)[:,None])<=3.
    return dict(near=near&legal,high=high,past=high[k],z=current,ok=valid,
                gap=abs(current-position),start=start)


def trace(s,v,a,mask,hold,conservative,decay):
    if mask.shape!=v.shape:
        raise ValueError('Missing decision')
    limit=8. if conservative else 18.
    weight=.70 if conservative else .85
    out=s.copy()
    x=xy(s)
    last=None
    pos=0j
    origin=0j
    active=-100
    smooth=0j
    for i in range(len(v)):
        if not a['ok'][i]:
            active=-100
            smooth=0j
            continue
        if last is None:
            last=i
            pos=x[i]
            continue
        if a['start'][i]==i:
            active=-100
            smooth=0j
        elif mask[i]:
            origin=a['z'][i]
            active=i
        elif i-active<hold:
            origin+=v[i]
        delta=0j
        if i-active<hold:
            err=origin-x[i]
            delta=err*(weight*min(1.,limit/max(abs(err),1.e-8))*min(1.,(hold+active-i)/2.))
        smooth=.65*smooth+.35*delta if decay else delta
        change=x[i]+smooth-pos
        # Resume from the last *displayed* position across an observation gap.
        pos+=change*min(1.,1.5*(i-last)/max(abs(change),1.e-8))
        last=i
        out[i,:2]=pos.real,pos.imag
    return out


def choose(s,v,obs,conservative):
    a=matched(s,v,obs)
    views={'baseline':s}
    masks={}
    for key,threshold,count in [('standard',.60,2),('loose',.4,2),('strict',.80,2),
                                ('single',.60,1),('long',.60,2),('decay',.60,2)]:
        votes=(a['near']&(a['past']>=threshold)).sum(1)
        use=(votes>=count)&(a['high']>=threshold)&(a['gap']>=1.)&(a['start']!=np.arange(len(v)))
        if conservative:
            use&=a['gap']<=18.
        masks[key]=use
        hold=16 if key=='long' else (4 if conservative else 8)
        views[key]=trace(s,v,a,use,hold,conservative,key=='decay')
    return views,masks
