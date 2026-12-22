"""Causal downstream adapter for one magnetic or combined survey feature per tick.

The existing IMU/map estimator supplies prior (east,north,floor) and complex step in
metres. A feature row must come from the same upstream schema as signal_match.features.
No validation marker, known route or label timestamps enter this class.
"""
from collections import deque
import numpy as np
from signal_match.align import likelihood
from .live import BUFFER
from .model import candidates,learn_scores,choose,NAMES
from .physical import Follow


class Corrector:
    def __init__(self,*,index,model,rank,ref,t0,wireless):
        self.index = index
        self.model = model
        self.rank = rank
        self.t = t0
        self.ref = ref
        self.last = t0
        self.follow = Follow(ref,wireless)
        self.window = deque(maxlen=BUFFER)

    def step(self,t,prior,step,feature,available):
        if not np.isfinite(t) or abs(t-self.t-.5)>.001:raise ValueError('Missing tick')
        x = np.asarray(feature,float)
        state = np.asarray(prior,float)
        if state.shape!=(3,) or not np.isfinite(step):raise ValueError('Expected current position and step')
        if x.shape!=self.model[0]['keep'].shape or not np.isfinite(x).all():
            raise ValueError('Wrong feature row')
        pts,p = likelihood(self.model,(x[None],np.array([bool(available)])))
        self.window.append((state.copy(),complex(step),p[0]))
        self.t = t
        prior,v,prob = map(np.array,zip(*self.window))
        z,X = candidates(dict(prior=prior,v=v),pts,prob,self.index,np.array([len(prior)-1]))
        pred = choose(z,learn_scores(X,self.rank))['cluster'][0]
        if np.isfinite(state).all():
            jump = pred-self.ref
            self.ref += jump*min(1.,3.*(t-self.last)/max(1.e-9,abs(jump)))
            self.last = t
            pred = self.ref
        else:
            pred = complex(np.nan,np.nan)
        raw = z[0,NAMES.index('local')]
        out = self.follow.step(step,raw,pred,state[2],bool(available))
        if not np.isfinite(state).all():return {k:state.copy() for k in out}
        return {k:np.array([a.real,a.imag,state[2]]) for k,a in out.items()}
