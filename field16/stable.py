"""Track one sustained magnetic correction and coast until reliable evidence returns."""
import numpy as np
from route_transfer.online import cap


class State:
    def __init__(self):
        self.last = self.floor = self.fix = self.trial = None
        self.mass = self.power = 0.
        self.misses = 0

    def observe(self,base,delta,point,weight,stale):
        # Both hypotheses advance with the same observed motion. Do not replace
        # a confirmed position at the first conflicting observation.
        if self.trial is not None:
            self.trial += delta
        if self.fix is not None:
            self.fix += delta
        self.power *= np.exp(-.007-.016*abs(delta))
        self.mass *= .82
        self.misses += 1
        trust = weight/(1.+(abs(point-base)/(8.+36.*stale))**2)
        if trust<.16:
            return
        if self.fix is not None and abs(point-self.fix)<7.:
            self.fix += cap((point-self.fix)*(.12+.38*trust),1.4)
            self.power = .78*self.power+.22*trust
            self.misses = 0
            self.trial = None
            self.mass = 0.
            return
        if self.trial is None or abs(point-self.trial)>5.:
            self.trial,self.mass = point,trust
        else:
            self.mass += trust
            self.trial += (point-self.trial)*trust/self.mass
        if self.mass>1.25+1.15*self.power:
            self.fix = self.trial
            self.power = max(trust,self.mass/4.)
            self.misses = 0
            self.mass,self.trial = 0.,None

    def step(self,row,age,delta,point,weight):
        result = np.array(row,copy=True)
        if not np.isfinite(row).all():
            self.__init__()
            return result
        if self.floor!=row[2]:
            old = self.last
            self.__init__()
            self.floor = row[2]
            self.last = old
        base = complex(*row[:2])
        stale = np.clip((age-2.)/12.,0.,1.)
        self.observe(base,delta,point,weight,stale)
        if self.fix is not None and (self.power<.055 or self.misses>=80):
            self.fix,self.power = None,0.
        strength = min(1.,max(0.,(self.power-.07)/.37))
        if self.last is None or (self.fix is None and abs(base-self.last)<=1.5):
            self.last = base
        else:
            target = base
            if self.fix is not None:
                target += (.37+.63*stale)*strength*cap(self.fix-base,10.+30.*stale)
            predicted = self.last+cap(delta,1.5)
            self.last += cap(predicted+cap((target-predicted)*.22,.92)-self.last,1.5)
        result[:2] = self.last.real,self.last.imag
        return result


def render(view,age,v,anchors):
    state = State()
    return np.asarray([state.step(*args) for args in zip(view,age,v,*anchors,strict=True)])
