"""Runtime coverage guard for the combined model, downstream of IMU/map position."""
import numpy as np
from .coverage import allow
from .online import Corrector


class Registered:
    """One bounded coordinate every 0.5s, with a record of whether the area is covered."""
    def __init__(self,*,catalog,index,model,rank,ref,t0):
        self.catalog = np.array(catalog,float)
        self.available = model[1]
        self.inner = Corrector(index=index,model=model,rank=rank,ref=ref,t0=t0,wireless=True)
        self.covered = False
        if not set(map(tuple,self.available)).issubset(set(map(tuple,self.catalog))):
            raise ValueError('Signal model not aligned to the map')

    def step(self,t,prior,step,feature,available):
        state = np.asarray(prior,float)
        ok = bool(allow(state[None],self.catalog,self.available)[0])
        # Keep detector history intact. Ignore its proposed destination outside coverage.
        previous = self.inner.follow.positions['control']
        position = self.inner.step(t,state,step,feature,available)['control']
        self.covered = ok
        if ok or not np.isfinite(state).all():return position
        diff = complex(*state[:2])-previous
        xy = previous+diff*min(1.,1.5/max(abs(diff),1.e-9))
        self.inner.follow.positions['control'] = xy
        return np.array([xy.real,xy.imag,state[2]])
