"""Estimate candidate value and move only within the display bounds."""
import numpy as np
from signal_sequence import control
from . import features


def assess(s,v,r,models):
    x,ok=features.frame(s,v,r)
    score=np.zeros(ok.shape,'f4')
    gain=np.full(ok.shape,-2.,'f4')
    if ok.any():
        vals=x[ok]
        score[ok]=models['quality'].predict(vals).clip(0.,1.)
        gain[ok]=models['benefit'].predict(vals).clip(-2.,1.)
    return dict(score=score,gain=gain)


def choose(s,v,r,pred):
    a=features.expand(s,v,r,pred['score'])
    i=np.arange(len(s))
    q=a['score']
    valid=a['valid']
    gain=np.where(valid,pred['gain'][i//2],-2.)
    w=q.argmax(1)
    j=gain.argmax(1)
    top=a['z'][i,w]
    target=a['z'][i,j]
    ok=valid[i,j]
    near=valid&(abs(a['z']-top[:,None])<=5.)&(q>=.45)
    base=features.xy(s)
    d=abs(target-base)
    close=abs(top-base)
    came=q[i,w]
    accept=(close>=1.)&(close<=20.)&(came>=.7)&valid[i,w]
    expected=gain[i,j]
    active=ok&(d>=1.)&(d<=20.)&(expected>=.18)&(q[i,j]>=.42)
    strict=active&(expected>=.40)&(q[i,j]>=.60)
    def run(goal,use):
        return control.follow(s,v,goal,use&(i%2==0),blend=.8,limit=12.,hold=4)
    views=dict(baseline=s,value=run(target,active),strict=run(target,strict),
           quality=run(top,accept),cluster=run(top,accept&(near.sum(1)>=2)))
    return a,views,dict(first=top,peak=came,goal=target,conf=q[i,j],trust=active,
                        strict=strict,accept=accept,expected=expected)
