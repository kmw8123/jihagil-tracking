"""Navigation overlay with continuous innovation checks in the pedestrian frame."""
from collections import deque
import math
import numpy as np
from corridor_bank.controller import Controller
from walking_signal.screen import Screen
from stable_level.display import FloorDisplay
from .attention import evidence,predict,HISTORY,batch,combine

POLICIES=('attention','patience','hybrid','budget','combined')


class Gate:
    """Bound the pursuit of implausible targets until recent steps support the change."""
    def __init__(self,t0,ref,pressure,policy):
        if policy not in POLICIES:raise ValueError('Unknown policy')
        self.policy=policy
        self.rate=Controller(t0,ref,'adaptive')
        self.screen=Screen(t0,ref)
        self.floor=FloorDisplay(pressure)
        self.level=None
        self.cum=0j
        self.offsets=deque(maxlen=24)
        self.last=t0
        self.credit=3.

    def step(self,t,level,v,target,radio):
        if not np.isfinite(t) or abs(t-self.last-.5)>.0001 or not np.isfinite(v):
            raise ValueError('Expected one half-second step')
        self.last=t
        self.cum+=v
        if not np.isfinite(level) or self.level!=level:self.offsets.clear()
        self.level=level
        if np.isfinite(level):
            if not np.isfinite(target):raise ValueError('Missing target on a valid floor')
            err=target-self.rate.pos-v
            offset=target-self.cum
            self.offsets.append(offset)
            if self.policy in ('patience','hybrid','combined') and abs(err)>5.:
                # A distant target must travel with the walker for several consecutive ticks.
                # Prefer waiting over starting a long correction toward another corridor.
                n=0
                for past in reversed(self.offsets):
                    if abs(past-offset)>4.:break
                    n+=1
                needed=min(12,2+int(abs(err)/4.))
                if radio:needed=max(2,needed//2)
                if n<needed:
                    target=self.rate.pos+v+err*(.16/abs(err))
        state=self.rate.step(t,v,level,target)
        current=self.screen.pos
        shown=self.screen.step(t,v,state)
        if self.policy in ('budget','combined') and np.isfinite(level):
            delta=self.screen.pos-current
            self.credit=min(5.,self.credit+abs(v)*1.18+.015)
            if abs(delta)>self.credit and not radio:
                delta*=self.credit/max(abs(delta),1.e-9)
                self.screen.pos=current+delta
                shown[:2]=[self.screen.pos.real,self.screen.pos.imag]
            self.credit=max(0.,self.credit-abs(delta))
        return self.floor.screen(shown)


def track(d,net):
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    v=d['active']
    sig=evidence(d['pts'],d['p'],level)
    shifted=predict(d['z'],v,level,sig,net)
    out=dict(prior=d['view'])
    for name in POLICIES:
        gate=Gate(d['start'][0],d['ref'].item(),bool(d['pressure']),name)
        target=shifted if name in ('attention','hybrid','combined') else d['z']
        out[name]=np.stack([gate.step(*args) for args in zip(d['t'],level,v,target,d['radio'],strict=True)])
        np.testing.assert_array_equal(out[name][:,2],out['prior'][:,2])
    return out
