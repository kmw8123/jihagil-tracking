"""Compare reference movement with recent displacement, and refuse unsupported jumps."""
import numpy as np
from . import control as c,early,update


def now(s,v,r):
    start=early.before(s[:,2])
    k=np.arange(len(s))-early.LEAD
    d=np.cumsum(v)
    recent=(d-d[np.maximum(k,start)])[:,None]
    ref=dict(r,z=r['z']-r['remaining'])
    original=dict(r,z=r['z']-recent)
    return ref,original


def vote(s,v,r):
    a=c.history(s,v,r)
    b=c.evidence(a)
    b['trust']=((b['distance']>=1.)&(b['distance']<=20.)&(b['conf']>=.60)
        &(b['edge']>.19)&(b['agreement']>=2)&(b['recent']>.3)&(b['improve']>.14))
    return dict(b,first=a['prior'][:,0],peak=a['high'][:,0])


def solve(s,v,r,lead):
    ref,recent=now(s,v,lead)
    a=vote(s,v,ref)
    b=vote(s,v,recent)
    current=vote(s,v,r)
    agreement=(abs(a['goal']-b['goal'])<=3.)&(b['conf']>.45)
    agrees_now=(abs(a['goal']-current['goal'])<=5.)&(current['conf']>.45)
    # A strong approach can precede a present fix. A conflicting strong current fix vetoes it.
    sufficient=agrees_now|((current['conf']<.6)&(a['conf']>.72))
    use=a['trust']&agreement&sufficient
    target=.6*a['goal']+.4*b['goal']
    target=np.where(agrees_now,.7*target+.3*current['goal'],target)
    f=s[:,2]
    count=update.count(lead['events'],f,10)
    fresh=count[:,-1]>=2
    views=dict(baseline=s,reference=c.follow(s,v,a['goal'],a['trust']),
        recent=c.follow(s,v,b['goal'],b['trust']),
        combined=c.follow(s,v,target,use),fresh=c.follow(s,v,target,use&fresh))
    diag=dict(goal=target,conf=a['conf'],trust=use,first=a['first'],peak=a['peak'],
        known=fresh,receiver=count,has_new=update.count(lead['events'],f,2)[:,-1]>0,
        present=current['trust'],alone=a['trust'],ref=a['goal'])
    return ref,views,diag
