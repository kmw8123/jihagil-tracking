"""Stabilize the difference of two causal estimates, leaving shared motion alone."""
import numpy as np
from aihub71420.glide import cap
from .bounded import STEP

POLICIES=('linear','damped','far','coherent')


class Difference:
    """Both input screens use the same measurements, floor and time grid."""
    def __init__(self,policy='damped'):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy=policy
        self.pos=None
        self.last=None
        self.previous=None
        self.level=None
        self.filtered=0j

    def step(self,base,rapid,block):
        x=complex(*base[:2])
        z=complex(*rapid[:2])
        f=rapid[2]
        if not np.isfinite(z) or not np.isfinite(f):
            self.__init__(self.policy)
            return tuple(rapid)
        if self.pos is None:
            self.pos=z
        same=(f==base[2] and f==self.level and np.isfinite(x) and not block)
        delta=z-x
        if not same:
            self.previous=self.last=None
            self.filtered=0j
            aim=z
        else:
            if self.last is None:
                self.last=0j
            if self.previous is None:
                self.previous=0j
            # Persistent differences survive averaging. A large new displacement can
            # take precedence over the gradual branch without moving the common path.
            mean=.40*delta+.35*self.last+.25*self.previous
            far=min(1.,max(0.,(abs(delta)-1.)/2.))
            if self.policy=='linear':
                offset=mean
            elif self.policy=='damped':
                self.filtered+=.35*(delta-self.filtered)
                offset=self.filtered+far*(delta-self.filtered)
            elif self.policy=='far':
                offset=delta*far
            else:
                total=abs(delta)+abs(self.last)+abs(self.previous)
                steady=abs(delta+self.last+self.previous)/max(.01,total)
                scale=min(1.,abs(mean))*steady
                offset=far*delta+(1.-far)*scale*mean
            self.previous,self.last=self.last,delta
            aim=x+offset
        self.pos+=cap(aim-self.pos,STEP)
        self.level=f
        return self.pos.real,self.pos.imag,f


def apply(w,base,policy):
    s=w['screen']
    np.testing.assert_array_equal(s[:,2],base[:,2])
    ctrl=Difference(policy)
    block=w['take']|(s[:,2]!=w['level'])
    return np.array([ctrl.step(*row) for row in zip(base,s,block,strict=True)])
