"""Agree across independent scan arrivals before moving a drifting population."""
import numpy as np
from tracking.train import xy
from uah_trial import tracker, vertical, landings


class Recovery(tracker.Cloud):
    """Use pre-resampling hypotheses for an occasional translation, never a snap."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.history = []
        self.integral = 0j

    def correct(self, proposal):
        z,p,trust = proposal
        self.history = [v for v in self.history if v[0]>=max(self.arrival,self.tick-44)]
        if trust >= .23:
            self.history.append((self.tick,z-self.integral,p,trust))
        if len(self.history)<2 or trust<.23:
            return super().correct(proposal)
        pos = np.concatenate([row[1] for row in self.history])+self.integral
        w = np.concatenate([q*c*c*np.exp((t-self.tick)/21.) for t,_,q,c in self.history])
        w /= w.sum()
        kernel = np.exp(-.5*(abs(pos[:,None]-pos[None,:])/5.)**2)
        mass = kernel @ w
        # Far-apart modes must not be averaged into a point between corridors.
        centre = self.w @ self.z/self.w.sum()
        support = mass/(1.+(abs(pos-centre)/20.)**2)**.35
        j = support.argmax()
        select = w*kernel[j]
        anchor = select @ pos/select.sum()
        distance = abs(anchor-centre)
        # Require two recent, spatially consistent measurements. Low-weight
        # alternatives cannot override the rest of the radio history.
        agree = sum(1 for _,u,q,c in self.history if
                    (np.exp(-.5*(abs(u+self.integral-anchor)/5.)**2) @ q)>.39 and c>=.38)
        if agree>=2 and 1.<distance<35. and mass[j]>.40:
            gain = min(.53,(mass[j]-.35)*.95)*min(1.,trust/.70)
            drift = (anchor-centre)*gain
            self.z += drift*min(1.,5./abs(drift))
        super().correct(proposal)


def estimate(a, plan, inertial, events, cores=None):
    if set(a)!={'t','start','origin','pressure','s','height','gps'}:
        raise ValueError('Unexpected context')
    level = vertical.predict(a['pressure'],a['start'][3],float(a['height']),a['s'][:,2])
    initial = complex(*xy(a['start'][None],a['origin'])[0])
    cloud = Recovery(initial,a['start'][3],plan)
    rise = landings.activity(a['pressure'],float(a['height']))
    u = inertial['turn']
    turns = .5*(u+np.r_[0.,u[:-1]])
    out = np.empty_like(a['s'])
    for i in range(len(out)):
        delta = inertial['v'][i]
        cloud.integral += delta*(1.-.58*rise[i])
        ok = np.isfinite(a['s'][i]).all()
        out[i] = cloud.update(delta,turns[i],inertial['quality'][i],level[i],a['gps'][i],
                              events.get(i),True,ok,rise[i],cores)
    return out
