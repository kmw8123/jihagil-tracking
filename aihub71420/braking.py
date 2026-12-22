"""Independent display control experiment. Require motion support for a sudden return."""
from math import isfinite
import numpy as np
from .advantage import STEP
from .glide import cap


def dot(x,y):
    return (x*y.conjugate()).real


class Brake:
    """Velocity error is short-lived. Preserve extra braking on an unsupported reversal."""
    def __init__(self):
        self.level=None
        self.pos=None
        self.velocity=0j
        self.v=0j
        self.repair=0j
        self.remaining=0

    def step(self,screen,active,choice,gain,blocked):
        s=complex(*screen[:2])
        f=screen[2]
        if not np.isfinite(s) or not isfinite(f):
            self.__init__()
            return tuple(screen)
        if self.pos is None:
            self.pos=s
            self.level=f
            return tuple(screen)
        if self.level!=f or blocked:
            self.remaining=0
            self.repair=0j
            gain=0.
        elif isfinite(gain) and gain>.08:
            self.remaining=5
        offset=(choice-s)*min(1.,max(0.,(gain-.08)/.25)) if isfinite(gain) and gain>.08 else 0j
        if not self.remaining:
            motion=cap(s-self.pos,STEP)
            self.repair=0j
        else:
            # After the last accepted fix, release the brake within two seconds.
            self.remaining-=1
            # Dampen the correction, leave the IMU motion unchanged.
            residual=s+offset-(self.pos+active)
            motion=active+.75*residual+.25*self.repair
            # Brake before a turn beyond a right angle unless the IMU supports it.
            if dot(motion,self.velocity)<0 and dot(active,self.velocity)>=0:
                motion=.5*active
            elif dot(motion,self.velocity)<0 and dot(active,self.v)>=0:
                motion=.5*active
                if dot(motion,self.velocity)<0:
                    motion=0j
            motion=cap(motion,1. if abs(active)<.2 else STEP)
            self.repair=motion-active
        self.pos+=motion
        self.level=f
        self.velocity=motion
        self.v=active
        return self.pos.real,self.pos.imag,f


def brake(w,z,g):
    controller=Brake()
    return np.array([controller.step(*row) for row in zip(w['screen'],w['active'],z,g,
        w['take']|(w['level']!=w['screen'][:,2]),strict=True)])
