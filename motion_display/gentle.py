"""Motion-preserving secondary trial after direct release caused heavy jitter."""
import math
import numpy as np
from .screen import Follow,confidence

OPTIONS=('bounded','along')


class Gentle:
    """Limit how quickly a correction can disturb the original display trajectory."""
    def __init__(self,t0,start,policy='bounded'):
        if policy not in OPTIONS:raise ValueError('Unknown policy')
        self.policy=policy
        self.follow=Follow(t0,start,'momentum')
        self.offset=0j
        self.previous=None
        self.floor=None

    def step(self,t,level,v,z,base,blocked,support,current):
        if level!=self.floor or not math.isfinite(level):
            self.offset=0j
            self.previous=None
        self.floor=level
        gain=0.
        desired=0j
        if math.isfinite(level) and not blocked:
            # A one-frame spike is high risk. A repeated displacement is more credible.
            reprojection=0. if self.previous is None else abs(z-self.previous-v)
            coherent=math.exp(-.5*(reprojection/3.)**2) if self.previous is not None else 0.
            gain=support*(.25+.5*coherent+.25*max(0.,support-current))
            desired=gain*(z-base)
            if self.policy=='along':
                # Keep only the portion of the correction along the walking direction.
                direction=v/max(.25,abs(v))
                desired=direction*(desired*direction.conjugate()).real
        self.previous=z if math.isfinite(level) and not blocked else None
        # A bounded first-order pursuit keeps the offset within 1 m and limits
        # any change relative to the baseline to 0.25 m per half-second update.
        desired*=min(1.,1./max(1.e-8,abs(desired)))
        diff=desired-self.offset
        self.offset+=diff*min(.5,.25/max(1.e-8,abs(diff)))
        return self.follow.step(t,level,v,z,base+self.offset,blocked,support,current)


def replay(d,q,z,policies=OPTIONS):
    from gap_control.adaptive import Navigator
    initial=(d['start'][0],d['ref'].item())
    nav=Navigator(*initial,bool(d['pressure']),'selective')
    followers={key:Gentle(*initial,key) for key in policies}
    frames={key:[] for key in ('prior',*policies)}
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    values=zip(d['t'],level,d['active'],z,d['radio'],q['z'],q['w'],d['take'],strict=True)
    for t,l,v,target,radio,loc,w,take in values:
        state=nav.step(t,l,v,target,radio)
        frames['prior'].append(state)
        base=complex(*state[:2])
        mass,here=confidence(target,base,loc,w)
        for name,viewer in followers.items():
            a=viewer.step(t,l,v,target,base,nav.rejected or take,mass,here)
            frames[name].append((a.real,a.imag,state[2]))
    return {k:np.asarray(v) for k,v in frames.items()}


def display(d,q,z,policy='bounded'):
    return replay(d,q,z,(policy,))[policy]
