"""A bounded-state step interface downstream of the existing sensor and base trackers."""
from collections import deque
import numpy as np
from .model import candidates,learn_scores,choose,WINDOW

# The oldest position evidence is 30s old; time-since-reset saturates at 35s.
BUFFER = max(WINDOW,1+int(35./.5))


class Live:
    def __init__(self,index,points,weights,t0,ref):
        self.index = index
        self.points = points
        self.weights = weights
        self.time = t0
        self.last = {k:(float(t0),complex(ref)) for k in ('best','cluster')}
        self.items = deque(maxlen=BUFFER)

    def step(self,t,prior,delta,prob):
        if not np.isfinite(t) or abs(t-self.time-.5)>.001:
            raise ValueError('Provide each 0.5s tick including explicit gaps')
        level = np.asarray(prior,float)
        obs = np.asarray(prob,float)
        if level.shape!=(3,) or obs.shape!=(len(self.points),):
            raise ValueError('Unexpected dimensions')
        if not np.isfinite(obs).all() or not np.isfinite(delta) or np.any(obs<0.):
            raise ValueError('Invalid sensor state')
        self.time = t
        self.items.append((level.copy(),complex(delta),obs.copy()))
        prev,v,p = map(np.array,zip(*self.items))
        n = len(prev)
        z,x = candidates(dict(prior=prev,v=v),self.points,p,self.index,np.array([n-1]))
        q = learn_scores(x,self.weights)
        estimate = choose(z,q)
        output = {}
        for k,arr in estimate.items():
            result = level.copy()
            if np.isfinite(level).all():
                time,old = self.last[k]
                jump = arr[0]-old
                point = old+jump*min(1.,3.*(t-time)/max(abs(jump),1.e-9))
                result[:2] = [point.real,point.imag]
                self.last[k] = (t,point)
            output[k] = result
        return output
