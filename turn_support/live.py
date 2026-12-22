"""Streaming form of damped/ahead for comparing a constrained radio profile."""
from collections import deque
import numpy as np
from .damped import Rate,clip


class Assist:
    """Call once per 0.5s, after the original display has decided its current floor."""
    def __init__(self,ref):
        self.rate=Rate(ref)
        self.recent=deque(maxlen=3)
        self.steps=deque(maxlen=3)
        self.level=None
        self.travel=0j

    def step(self,screen,v,z):
        if (np.shape(screen)!=(3,) or not np.isfinite(screen).all() or
            not np.isfinite(v) or not np.isfinite(z)):raise ValueError('Nonfinite input')
        level=screen[2]
        xy=complex(*screen[:2])
        if self.level!=level:
            self.recent.clear()
            self.steps.clear()
            self.level=level
        self.travel+=v
        self.recent.append(z-self.travel)
        self.steps.append(v)
        shift=0j
        if len(self.recent)==3:
            rem=z-xy
            direction=sum(self.steps)
            dot=(direction.conjugate()*rem).real/max(abs(direction)*abs(rem),1.e-8)
            forward=min(1.,max(0.,2.*dot))*min(1.,abs(direction)/.6)
            quality=min(1.,max(0.,(4.-abs(self.recent[-1]-self.recent[0]))/3.))
            shift=clip(.8*rem,2.5)*forward*quality
        return self.rate.step(level,xy+shift,v)
