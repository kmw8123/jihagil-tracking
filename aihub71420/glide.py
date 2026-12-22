"""Apply learned offsets gradually, leaving the original inertial displacement intact."""
from math import isfinite
import numpy as np
from .advantage import STEP


def cap(z,r):
    return z if abs(z)<=r else z*(r/abs(z))


def opposing(a,b):
    return (a.conjugate()*b).real<-.5*abs(a)*abs(b)


class Glide:
    """Use past display velocity to brake a correction before it reverses the user."""
    def __init__(self):
        self.last=None
        self.pos=None
        self.level=None
        self.step=0j
        self.repair=0j

    def update(self,screen,active,choice,gain,blocked):
        s=complex(*screen[:2])
        f=screen[2]
        if not np.isfinite(s) or not isfinite(f):
            self.__init__()
            return tuple(screen)
        if self.pos is None:
            self.pos=self.last=s
            self.level=f
            return tuple(screen)
        v=s-self.last
        if blocked or self.level!=f or not isfinite(gain):
            gain=0.
            self.repair=0j
        command=(choice-s)*min(1.,max(0.,(gain-.08)/.25)) if gain>.08 else 0j
        # Constant offset preserves the motion of the unmodified path.
        # Drive only the residual in a moving frame, taper near the set point.
        error=command-(self.pos-self.last)
        assist=cap(.50*error,.60)
        u=.5*assist+.5*self.repair
        if abs(error)<.02:
            u=error
        elif (u*error.conjugate()).real<0:
            u=0j
        move=cap(v+u,STEP)
        if abs(active)<.2 and abs(move)>1.:
            move=cap(move,max(1.,abs(v)))
        if (abs(u)>1.e-6 and opposing(self.step,move) and
            not opposing(self.step,active) and not opposing(self.step,v)):
            # The extra correction alone would reverse the previous display.
            move=v
        move=cap(move,STEP)
        self.pos+=move
        self.step=move
        self.repair=cap(move-v,.60)
        self.last=s
        self.level=f
        return self.pos.real,self.pos.imag,f


def glide(w,choice,gain):
    control=Glide()
    return np.array([control.update(*a) for a in zip(w['screen'],w['active'],choice,gain,
                       w['take']|(w['level']!=w['screen'][:,2]),strict=True)])
