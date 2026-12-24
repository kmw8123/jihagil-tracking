"""Causal horizontal displacement. No labels, routes, future confidence or selected destination."""
from collections import deque
import numpy as np
from route_transfer.online import cap
from . import check,frames,network

ARMS=('previous','now','time','cautious')


def choose(data,models):
    selected={k:[] for k in models}
    for x,z,ok in frames.batches(data,np.arange(0,len(data['v']),2)):
        row=np.arange(len(z))
        for k,params in models.items():
            ratings=np.full(z.shape,-2.)
            ratings[ok]=network.predict(k,params,x[ok])[:,0]
            best=ratings.argmax(1)
            selected[k].append((z[row,best],ratings[row,best]))
    return {k:tuple(np.concatenate(a) for a in zip(*g,strict=True)) for k,g in selected.items()}


def apply(data,output,conservative=False):
    good,start,u,_=frames.field.parts(data)
    b=data['base']
    result=b.copy()
    loc,gain=output
    check(loc.shape==gain.shape==((len(b)+1)//2,) and np.isfinite(gain).all(),'Decision size')
    cut,needed,width,reach,fraction=(.30,3,3.,8.,.70) if conservative else (.15,2,3.5,16.,.85)
    recent=deque(maxlen=needed+1)
    hold=-1
    goal=None
    pos=None
    offset=0j
    last=-1
    for i,a in enumerate(b):
        if start[i]==i:
            recent.clear()
            hold=-1
            goal=None
            offset=0j
        if not np.isfinite(a).all():
            continue
        here=complex(*a[:2])
        if good[i] and i%2==0:
            j=i//2
            vote=loc[j]-u[i] if gain[j]>cut and np.isfinite(loc[j]) else None
            recent.append(vote)
            if vote is not None:
                cluster=[x for x in recent if x is not None and abs(x-vote)<=width]
                if len(cluster)>=needed:
                    goal=.5*(vote+sum(cluster)/len(cluster))
                    hold=i+4
        wanted=0j
        if goal is not None and i<=hold:
            wanted=fraction*cap(goal+u[i]-here,reach)
        offset+=cap(.54*(wanted-offset),.85)
        if not wanted and abs(offset)<.01:
            offset=0j
        if pos is None:
            pos=here
        else:
            pos+=cap(here+offset-pos,1.5*(i-last))
        last=i
        result[i,:2]=pos.real,pos.imag
    return result


def replay(data,models):
    outputs=choose(data,models)
    return dict(previous=data['base'],now=apply(data,outputs['now']),time=apply(data,outputs['time']),
                cautious=apply(data,outputs['time'],True))
