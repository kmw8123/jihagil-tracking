"""Bounded online feedback from distance-indexed evidence on one predicted floor."""
import numpy as np
from route_transfer.online import cap


def costs(diagram,z,prob,levels,velocity):
    # Soft evidence at each candidate and halfway along the most recent
    # estimated half-step. Do not assume that every mark on the plan is solid.
    result = np.zeros_like(prob)
    for f in range(4):
        i,j = np.where((prob>0)&(levels[:,None]==f))
        if len(i):
            now = z[i,j]
            result[i,j] = np.maximum(diagram.penalty(now,f),
                                     diagram.penalty(now-.5*velocity[i],f))
    return result


def vote(z,p,cost,prior,uncertainty):
    if len(p)==0 or p.max()<.08:
        return None
    valid = p>.05
    c = z[valid]
    w = p[valid]**2*np.exp(-1.4*cost[valid])
    # Retain multiple modes until spatial consensus. A small outlier floor
    # prevents a single stale map hypothesis from vetoing all new evidence.
    local = 1./(1.+(abs(c-prior)/uncertainty)**2)
    support = np.exp(-.5*(abs(c[:,None]-c[None,:])/4.)**2)
    mass = support @ w
    best = (mass*(.018+local)).argmax()
    kernel = support[best]*w
    anchor = kernel @ c/kernel.sum()
    cluster = kernel.sum()/w.sum()
    peak = (kernel @ p[valid])/kernel.sum()
    score = peak*np.sqrt(cluster)*min(1.,2.*np.sqrt(local[best]))
    return anchor,float(score)


class Correction:
    def __init__(self):
        self.last = self.fix = self.level = None
        self.power = 0.
        self.support = 0

    def step(self,row,age,velocity,z,p,cost):
        if not np.isfinite(row).all():
            self.__init__()
            return np.array(row,copy=True)
        level = row[2]
        base = complex(*row[:2])
        if self.level!=level:
            self.level = level
            self.fix = None
            self.support = 0
            self.power = 0.
        if self.last is None:
            self.last = base
        if self.fix is not None:
            self.fix += velocity
        self.power *= .955
        stale = min(1.,age/20.)
        prior = base if self.fix is None else base+min(.8,self.power)*(self.fix-base)
        fresh = vote(z,p,cost,prior,7.+13.*stale)
        if fresh is not None:
            position,trust = fresh
            if trust>.12:
                if self.fix is None or abs(position-self.fix)>6.:
                    if trust>self.power*.75:
                        self.fix = position
                        self.support = 1
                        self.power = .38*trust
                else:
                    self.fix += (position-self.fix)*trust/(trust+1.4*self.power)
                    self.support += 1
                    self.power = .66*self.power+.34*trust
        target = base
        if self.fix is not None and self.support>=3:
            strength = np.clip((self.power-.13)/.45,0.,1.)
            target += (.42+.51*stale)*strength*cap(self.fix-base,10.+14.*stale)
        self.last += cap(target-self.last,1.5)
        return np.array([self.last.real,self.last.imag,level])


def render(view,age,velocity,z,p,cost):
    n = len(view)
    if (view.shape!=(n,3) or age.shape!=(n,) or (age<0.).any() or np.isnan(age).any()
        or velocity.shape!=(n,) or z.shape!=p.shape or p.shape!=cost.shape or len(p)!=n
        or not all(np.isfinite(x).all() for x in (velocity,z,p,cost))):
        raise ValueError('Unaligned or invalid observations')
    state = Correction()
    return np.array([state.step(*x) for x in zip(view,age,velocity,z,p,cost,strict=True)])
