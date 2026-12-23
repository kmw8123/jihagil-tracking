"""Decide on an intervention using only the two most recent predictions."""
from collections import Counter
import numpy as np
from route_transfer.online import cap
from history_rank import estimator as est
from . import features as ft,trees,check


def actions(inputs,model):
    feat,opt,x,valid,available=inputs
    risk=trees.predict(model['risk'],feat)
    risk[~available]=np.nan
    row,col=np.nonzero(valid)
    value=np.full(valid.shape,-np.inf)
    value[row,col]=trees.predict(model['gain'],ft.candidate_features(feat,x,row,col))
    idx=np.arange(len(feat)),np.argmax(value,axis=1)
    return risk,opt[idx],value[idx]


def apply(s,view,v,previous,action,sec,cutoff):
    check(sec in ft.SECONDS,'Incorrect horizon')
    risk,location,gain=action
    good,begin=est.segments(s,view,v)
    allow=(risk>=cutoff)&(gain>=.05)&good
    screen=previous.copy()
    latest=anchor=None
    stats=Counter(requests=0,active=0,cancel=0)
    for k,base in enumerate(est.coord(previous)):
        if not good[k] or k==begin[k] or not np.isfinite(base):
            stats['cancel']+=int(anchor is not None)
            anchor=None
        elif anchor is not None:
            anchor+=v[k]
        elif (allow[k] and allow[k-1] and k-1>begin[k] and
              abs(location[k-1]+v[k]-location[k])<=3.):
            anchor=location[k]
            until=k+sec*2
            stats['requests']+=1
        if not np.isfinite(base):
            continue
        target=base
        if anchor is not None:
            target=anchor
            stats['active']+=1
            if k>=until:
                anchor=None
        point=target if latest is None else last+cap(target-last,1.5*(k-latest))
        screen[k,:2]=point.real,point.imag
        latest,last=k,point
    return screen,stats


def predict(a,view,previous,radio,models,n):
    prefix={k:v[:(n+1)//2] if k in ('z','score') else v[:n] for k,v in a.items()
            if k in ('s','v','z','score')}
    inputs=ft.evidence(prefix,view[:n],radio,np.arange(n))
    paths,probs,activity={},{},{}
    for sec in ft.SECONDS:
        model=models[sec]
        action=actions(inputs,model)
        probs[sec]=action[0]
        for key,cutoff in [('warn',model['cutoff']),('gain',0.)]:
            name=key+str(sec)
            paths[name],activity[name]=apply(prefix['s'],view[:n],prefix['v'],
                                             previous[:n],action,sec,cutoff)
    return paths,probs,activity
