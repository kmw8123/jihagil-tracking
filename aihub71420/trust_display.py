"""Correction layer with no access to future signals or reference times."""
from math import isfinite
import numpy as np


class Blend:
    """Do not change floors. Permit a large correction only with consistent recent fixes."""
    def __init__(self,start,policy='normal'):
        if policy not in ('normal','strong','fixed'):
            raise ValueError('Invalid policy')
        self.policy=policy
        self.position=complex(start)
        self.level=None
        self.previous=None
        self.run=0

    def step(self,screen,velocity,blocked,fix,floor,quality):
        base=complex(*screen[:2])
        level=screen[2]
        ok=(not blocked and isfinite(level) and np.isfinite(fix)
            and isfinite(quality) and level==floor and np.isfinite(base))
        if not ok or self.level!=level:
            self.previous=None
            self.run=0
        self.level=level
        aim=base
        if ok:
            consistent=self.previous is not None and abs(fix-self.previous-velocity)<=2.5
            self.run=self.run+1 if consistent else 1
            self.previous=fix
            # p is the training estimate of P(correct floor AND error <=5m).
            g=max(0.,min(1.,(quality-.55)/.40))
            if self.policy=='fixed':
                g=.50
            if self.policy=='strong':
                g=max(0.,min(1.,(quality-.70)/.25))
            delta=fix-base
            limit=2.5
            gain=.35*g
            if self.run>=4:
                gain=.70*g
                limit=7.5
            if self.run>=8 and (quality>=.85 or self.policy=='fixed'):
                gain=.85*g
                limit=12.
            aim+=delta*min(gain,limit/max(.01,abs(delta)))
        if np.isfinite(self.position) and np.isfinite(aim):
            d=aim-self.position
            aim=self.position+d*min(1.,1.5/max(.01,abs(d)))
        self.position=aim
        return aim.real,aim.imag,level


def replay(screen,velocity,take,estimate,start,policy='normal'):
    state=Blend(start,policy)
    z,f,p,available=estimate
    return np.array([state.step(s,v,b or not valid,r,h,q) for s,v,b,r,h,q,valid in
                     zip(screen,velocity,take,z,f,p,available,strict=True)])
