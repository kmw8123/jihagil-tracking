"""Smooth short-lived corrections in the inertial frame without delaying sustained motion."""
from collections import deque
from math import isfinite
import numpy as np
from aihub71420.glide import cap
from aihub71420.braking import dot


class Transport:
    """State is the last two observation offsets from the physical motion estimate."""
    def __init__(self,policy='trend'):
        if policy not in ('mean','trend','brake'):
            raise ValueError('Unknown motion filter')
        self.policy=policy
        self.level=None
        self.pos=None
        self.buffer=deque(maxlen=2)
        self.move=0j
        self.step=0j

    def update(self,screen,v,block):
        z=complex(*screen[:2])
        f=screen[2]
        if not np.isfinite(z) or not isfinite(f):
            self.__init__(self.policy)
            return tuple(screen)
        if not np.isfinite(v):
            raise ValueError('Invalid displacement')
        if self.pos is None:
            self.pos=z
        reset=block or self.level!=f
        if reset:
            self.buffer.clear()
        if len(self.buffer)==2:
            # Compare three simultaneous estimates of this same location.
            a,b=self.buffer
            a+=v
            b+=v
            dc=z-b
            db=b-a
            if self.policy=='mean':
                goal=.50*z+.33*b+.17*a
            else:
                # Corrections that persist and point the same way can be delivered now.
                turn=dot(db,dc)/max(.01,abs(db)*abs(dc))
                retain=min(1.,max(0.,.5+.6*turn))
                avg=.34*z+.46*b+.20*a
                goal=avg+retain*(z-avg)
            delta=goal-self.pos
            if self.policy=='brake' and dot(delta,self.move)<0.:
                # Leave a physical U-turn untouched; damp an unsupported reversal.
                if dot(v,self.step)>=0. and abs(dc)<3.:
                    delta=.35*delta+.65*v
        else:
            delta=z-self.pos
        bound=1. if abs(v)<.2 and not reset else 1.5
        move=cap(delta,bound)
        self.pos+=move
        if self.buffer:
            self.buffer[-1]+=v
        if not block:
            self.buffer.append(z)
        self.move=move
        self.step=v
        self.level=f
        return (self.pos.real,self.pos.imag,f)


def apply(w,s,policy):
    ctl=Transport(policy)
    block=w['take']|(s[:,2]!=w['level'])
    return np.array([ctl.update(*args) for args in zip(s,w['active'],block,strict=True)])
