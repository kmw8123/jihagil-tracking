"""Follow the physical displacement subject to both speed and deviation constraints."""
from math import sqrt
import numpy as np
from aihub71420.glide import cap
from aihub71420.braking import dot

STEP=1.5
POLICIES=('physical','follow','tight','responsive')


def project(aim,previous,obs,radius):
    """Closest point in two disks, centres previous and obs. All values in metres."""
    if not (0.<radius<STEP):
        raise ValueError('Invalid allowed separation')
    if not np.isfinite([aim,previous,obs]).all():
        raise ValueError('Non-finite proposal')
    d=abs(obs-previous)
    if d>STEP+radius+1.e-6:
        raise ValueError('Inconsistent input speed or tracking state')
    x=previous+cap(aim-previous,STEP)
    if abs(x-obs)<=radius+1.e-10:
        return x
    y=obs+cap(aim-obs,radius)
    if abs(y-previous)<=STEP+1.e-10:
        return y
    # Both boundaries bind. Select the intersection closer to the unconstrained aim.
    if d<1.e-9:
        return y
    axis=(obs-previous)/d
    along=(STEP**2-radius**2+d**2)/(2*d)
    side=sqrt(max(0.,STEP**2-along**2))
    cross=axis*1j
    origin=previous+axis*along
    return origin+cross*(side if dot(aim-origin,cross)>=0. else -side)


class Bounded:
    def __init__(self,policy='follow'):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy=policy
        self.radius=.60 if policy=='tight' else 1.
        self.pos=None
        self.last=None
        self.floor=None
        self.delta=0j

    def update(self,screen,v,block):
        obs=complex(*screen[:2])
        f=screen[2]
        if not np.isfinite(obs) or not np.isfinite(f):
            self.__init__(self.policy)
            return tuple(screen)
        if not np.isfinite(v):
            raise ValueError('Invalid motion')
        if self.pos is None:
            self.pos=obs
        if self.floor!=f or block or self.last is None:
            aim=obs
            self.delta=0j
        else:
            prior=self.pos+v
            gain=0. if self.policy=='physical' else .20
            inc=obs-self.last-v
            if self.policy=='responsive':
                similar=dot(self.delta,inc)/max(.01,abs(self.delta)*abs(inc))
                gain+=.65*max(0.,similar)
            aim=prior+gain*(obs-prior)
            self.delta=inc
        self.pos=project(aim,self.pos,obs,self.radius)
        self.floor=f
        self.last=None if block else obs
        return self.pos.real,self.pos.imag,f


def apply(w,policy):
    ctrl=Bounded(policy)
    s=w['screen']
    block=w['take']|(s[:,2]!=w['level'])
    return np.asarray([ctrl.update(*row) for row in zip(s,w['active'],block,strict=True)])
