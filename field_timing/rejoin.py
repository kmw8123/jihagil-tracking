"""A late-stage alternative: preserve the usual walking trajectory for small corrections."""
import numpy as np
from .steer import TimedFollow
from .audit import admissible
from aihub71420.glide import cap


class Rejoin:
    """Accelerate toward a strong fix, de-emphasise small shifts and coast back gently."""
    def __init__(self,release=True):
        self.selector=TimedFollow('fixed')
        self.release=release
        self.previous=None
        self.pos=None
        self.floor=None

    def step(self,base,v,allow,eligible,z,confidence):
        target,fire,tracking=self.selector.step(base,v,allow,eligible,z,confidence-.45)
        point=complex(*base[:2])
        f=base[2]
        if not np.isfinite(base).all():
            self.previous=self.pos=self.floor=None
            return tuple(base),False,False
        if self.pos is None:
            self.previous=self.pos=point
        old=self.pos-self.previous
        diff=complex(*target[:2])-point
        # The last metre of discrepancy does not warrant an extra change in speed.
        mix=min(1.,max(0.,(abs(diff)-1.)/3.))
        desired=mix*diff if allow and self.floor==f else 0j
        if self.release and abs(desired)<abs(old) and allow and self.floor==f:
            desired=old+cap(desired-old,.45)
        step=cap(point+desired-self.pos,1.5)
        if abs(v)<.2 and abs(step)>1.:
            step=cap(step,max(1.,min(1.5,abs(point-self.previous))))
        self.pos+=step
        self.previous=point
        self.floor=f
        return (self.pos.real,self.pos.imag,f),fire,tracking


def adjust(w,original,a,eligible,release):
    controller=Rejoin(release)
    cols=zip(original,w['active'],admissible(w,a),eligible,a['position'],a['confidence'],strict=True)
    return np.asarray([controller.step(*args)[0] for args in cols])
