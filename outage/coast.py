"""Online correction with memory. No hard position resets at a scan receipt."""
import numpy as np
from route_transfer.online import cap
from uah_trial.tracker import evidence


class Coast:
    """Two competing displays and one velocity-propagated radio position."""
    def __init__(self):
        self.tick = -1
        self.step = 0j
        self.observed = -1000
        self.mass = self.odds = 0.
        self.anchor = self.last = None
        self.level = None

    def observe(self,scan,level,u,v):
        packet = evidence(scan,level,self.step)
        if packet is None:
            return
        z,p,confidence = packet
        if confidence<.25:
            return
        # Compare current candidates to the two map filters before deciding
        # how much of a new scan to retain during the next gap.
        affinity = np.exp(-.5*(abs(np.array([u,v])[:,None]-z[None,:])/7.)**2) @ p
        self.odds += confidence*np.log((.09+affinity[1])/(.09+affinity[0]))
        self.odds = float(np.clip(self.odds,-2.5,2.5))
        # Choose a single mode. Ambiguous parallel corridors have less weight.
        kernel = np.exp(-.5*(abs(z[:,None]-z[None,:])/6.)**2)
        support = kernel @ p
        peak = support.argmax()
        w = kernel[peak]*p
        weight = support[peak]*confidence
        if weight<.20:
            return
        point = w @ z/w.sum()
        if self.anchor is None or self.tick-self.observed>60:
            self.anchor = point
        else:
            # Motion prior shifts an old anchor to now. Never average
            # raw locations received at different times without propagation.
            self.anchor += (point-self.anchor)*weight/(weight+.55*self.mass)
        self.mass = min(1.,weight+.4*self.mass)
        self.observed = self.tick

    def update(self,a,b,delta,scan=None):
        self.tick += 1
        if np.isfinite(a).all()!=np.isfinite(b).all() or (np.isfinite(a).all() and a[2]!=b[2]):
            raise ValueError('Display clocks or levels disagree')
        if not np.isfinite(a).all():
            self.anchor = self.last = None
            self.mass = self.odds = 0.
            return np.array(a,copy=True)
        level = a[2]
        u,v = complex(*a[:2]),complex(*b[:2])
        if level!=self.level:
            self.level = level
            self.step = 0j
            self.anchor = None
            self.mass = self.odds = 0.
        self.step = .45*self.step+.55*delta
        self.mass *= .986
        self.odds *= .991
        if self.anchor is not None:
            self.anchor += delta
        if scan is not None:
            self.observe(scan,level,u,v)
        ratio = 1./(1.+np.exp(-self.odds))
        target = u+(v-u)*ratio
        if self.anchor is not None:
            target += self.mass*cap(self.anchor-target,10.)*.60
        if self.last is None:
            self.last = u
        else:
            prior = self.last+cap(delta,1.5)
            # Low-pass the innovation rather than the displayed position;
            # uniform forward motion is not delayed by this operation.
            next_position = prior+cap((target-prior)*.31,1.)
            self.last += cap(next_position-self.last,1.5)
        return np.array([self.last.real,self.last.imag,level])


def render(a,b,motion,events):
    if not len(a) or a.shape!=b.shape or a.shape!=(len(motion),3):
        raise ValueError('Unaligned displays')
    state = Coast()
    return np.asarray([state.update(x,y,v,events.get(i))
                       for i,(x,y,v) in enumerate(zip(a,b,motion,strict=True))])
