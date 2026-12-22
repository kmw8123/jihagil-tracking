"""Confirm agreement over one second before steering; never change floors."""
from math import isfinite
import numpy as np
from aihub71420.glide import cap
from .pool import K

POLICIES=('pool','single','straight','recent','route','session','open','once')


def decision(p,policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    if policy in ('route','session'):
        score=p[policy]
    else:
        score=(p['route']+p['session'])*.5
    valid=p['ok'].copy()
    if policy=='single':
        valid[:,np.arange(2*K)%K!=0]=False
    if policy=='straight':
        valid[:,K:]=False
    values=np.where(valid,score[:,:-1],-1.)
    row=np.arange(len(values))
    best=values.argmax(1)
    confidence=values[row,best]
    advantage=confidence-score[:,-1]
    thresholds=(.50,.15) if policy=='open' else (.65,.30)
    select=(confidence>=thresholds[0])&(advantage>=thresholds[1])
    return dict(z=p['z'][row,best],gain=p['g'][row,best],available=valid.any(1),
                key=best,select=select,confidence=confidence,advantage=advantage)


class Follow:
    def __init__(self,once=False):
        self.once=once
        self.pos=None
        self.floor=None
        self.reset()

    def reset(self):
        self.age=0
        self.gap=0
        self.locked=False
        self.goal=None
        self.scale=1.+0j

    def step(self,screen,v,usable,eligible,z,gain):
        f=screen[2]
        base=complex(*screen[:2])
        if not np.isfinite(base) or not isfinite(f):
            self.reset()
            self.pos=self.floor=None
            return tuple(screen),False,False
        if not np.isfinite(v):
            raise ValueError('Missing step')
        if self.pos is None:
            self.pos=base
        can=usable and self.floor==f
        if not can:
            self.reset()
        self.floor=f
        if self.goal is not None:
            self.goal+=v*self.scale
            self.age+=1
            self.gap+=1
            if self.gap>4:
                self.reset()
        accept=bool(can and eligible and np.isfinite(z) and np.isfinite(gain))
        if accept:
            if self.goal is not None and abs(self.goal-z)>4.:
                self.reset()
            if self.goal is None:
                self.goal=z
                self.scale=1.+gain
            else:
                self.goal+=.55*(z-self.goal)
                self.scale+=.50*(1.+gain-self.scale)
            self.gap=0
            if self.age>=2 or self.once:
                self.locked=True
        # If both agree at this scale no extra correction is required.
        if self.locked and abs(self.goal-base)<1.:
            self.reset()
        active=self.locked
        goal=self.goal if active else base
        limit=1. if active and abs(v)<.2 else 1.5
        self.pos+=cap(goal-self.pos,limit)
        return (self.pos.real,self.pos.imag,f),accept,active


def render(w,p,policy):
    d=decision(p,policy)
    tracker=Follow(policy=='once')
    results=[tracker.step(*args) for args in zip(w['screen'],w['active'],p['usable'],
             d['select'],d['z'],d['gain'],strict=True)]
    view,accept,active=(np.asarray(r) for r in zip(*results))
    return view,dict(d,accept=accept,active=active)
