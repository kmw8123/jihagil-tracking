"""Causal features for a decision to follow a magnetic fix. No marker clock here."""
import numpy as np
from stride_field.merge import align,per_frame
from .audit import admissible,pos

LAGS=np.array([0,2,4,6,8,12])
# A 6 s forecast during training uses at most 12 + 12 + 16 = 40 earlier frames.


def agreement(point,z,q,mask):
    distance=abs(z-point[:,None])
    mass=q*mask
    den=mass.sum(1).clip(1.e-8)
    return [(mass*np.exp(-.5*(distance/3.)**2)).sum(1)/den,
            (mass*(distance<=5.)).sum(1)/den,
            (mask&(distance<=4.)).sum(1),
            (mass*np.minimum(distance,25.)).sum(1)/den]


def evidence(w,data):
    n=len(data['v'])
    if n==0 or len(w['screen'])!=n:
        raise ValueError('Empty or inconsistent walk')
    a=align(data,'route')
    raw,support=per_frame(data,'route')
    x=pos(w['screen'])
    goal=w['goal']
    ok=admissible(w,a)
    valid=ok&a['ok']
    x=np.where(ok,x,0j)
    goal=np.where(ok,goal,0j)
    z=a['position']
    f=a['level']
    t=np.arange(n)
    split=np.r_[True,(f[1:]!=f[:-1])|~ok[1:]|~ok[:-1]]
    first=np.maximum.accumulate(np.where(split,t,0))
    j=t[:,None]-LAGS
    available=(j>=first[:,None])&ok[:,None]
    j=j.clip(0)
    motion=np.cumsum(data['v'])
    travel=np.cumsum(abs(data['v']))
    steps=motion[:,None]-motion[j]
    length=travel[:,None]-travel[j]
    distance=abs(z-x)
    delta=np.where(valid,z-x,0j)
    unit=delta/abs(delta).clip(.01)
    active=valid&(distance>=.75)
    out=[distance,abs(goal-z),abs(goal-x),abs(data['v']),a['confidence'],support,
         np.where(support>0,abs(raw-z),0.),np.where(support>0,abs(raw-x),0.),
         np.max(data['route'],axis=1),
         np.sum(data['route']>.1,axis=1)]
    for point,q,usable in [(raw,support,support>0.),(z,a['confidence'],valid),
                           (goal,np.ones(n),ok),(x,np.ones(n),ok)]:
        loc=point[j]+steps
        mask=available&usable[j]
        weight=q[j]*mask
        out.extend([mask.sum(1),weight.sum(1)])
        before=agreement(x,loc,weight,mask)
        after=agreement(z,loc,weight,mask)
        out.extend(before+after+[u-v for u,v in zip(after,before,strict=True)])
    for k in (1,2,4,5):
        idx=j[:,k]
        hold=available[:,k]
        move=steps[:,k]
        drift=x-x[idx]-move
        prior=goal-goal[idx]-move
        est=z-z[idx]-move
        past=valid[idx]&hold
        out.extend([hold,past,np.where(past,a['confidence'][idx],0.),
                    np.where(past,abs(est),0.),np.where(past,abs(delta[idx]),0.)])
        for q in [length[:,k],abs(move),abs(drift),abs(prior),
                  (unit.conj()*move).real,(unit.conj()*drift).real,
                  (unit.conj()*prior).real]:
            out.append(np.where(hold,q,0.))
    features=np.column_stack(out)
    features[~active]=0.
    if not np.isfinite(features).all():
        raise ValueError('Invalid features')
    return a,active,np.round(features,5).astype('f4')


def predict(w,data,models):
    a,act,x=evidence(w,data)
    scores={}
    for name,model in models.items():
        v=np.zeros(len(x))
        if act.any():
            v[act]=model.predict(x[act])
        scores[name]=v
    return a,act,scores
