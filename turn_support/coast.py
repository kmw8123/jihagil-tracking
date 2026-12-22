"""Compensate the average age of a 2 Hz held fix using past velocities only."""
from collections import deque
import numpy as np
from .damped import Rate,clip


class Coast:
    def __init__(self,ref,policy='half'):
        if policy not in ('half','course','assisted'):raise ValueError('Unknown profile')
        self.policy=policy
        self.rate=Rate(ref)
        self.steps=deque(maxlen=3)
        self.lag=deque(maxlen=3)
        self.total=0j
        self.level=None

    def step(self,screen,v,z):
        if (np.shape(screen)!=(3,) or not np.isfinite(screen).all() or
            not np.isfinite(v) or not np.isfinite(z)):raise ValueError('Invalid observation')
        xy=complex(*screen[:2])
        level=screen[2]
        if level!=self.level:
            self.steps.clear()
            self.lag.clear()
            self.level=level
        self.total+=v
        self.lag.append(z-self.total)
        self.steps.append(v)
        move=sum(self.steps)/len(self.steps)
        # Reduce extrapolation when the heading is still changing.
        shift=.5*move if self.policy=='half' else .5*move*max(0.,(move.conjugate()*v).real/
                                                      max(abs(v)*abs(move),1.e-8))
        if self.policy=='assisted' and len(self.lag)==3:
            rem=z-xy
            ahead=(move.conjugate()*rem).real/max(1.e-8,abs(move)*abs(rem))
            confidence=min(1.,max(0.,(4.-abs(self.lag[-1]-self.lag[0]))/3.))
            shift+=clip(.8*rem,2.5)*confidence*min(1.,max(0.,2.*ahead))*min(1.,abs(move)/.2)
        return self.rate.step(level,xy+shift,v)


def advance(screen,v,z,ref,policy='half'):
    c=Coast(ref,policy)
    return np.array([c.step(*r) for r in zip(screen,v,z,strict=True)])


def correction(screen,v,z,ref):
    return {k:advance(screen,v,z,ref,k) for k in ('half','course','assisted')}


if __name__=='__main__':
    from .validate import run,HERE,verify
    verify(HERE/'coast.json',run(correction))
