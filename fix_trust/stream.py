"""Bounded GNSS preprocessor: called before map filtering, every half second."""
from collections import deque
import numpy as np
from heading_drift.arbiter import infer
from .model import features,LIMIT


class Trust:
    def __init__(self,*,t0,ref,index,weights):
        self.t=float(t0)
        self.ref=complex(ref)
        self.index=index
        self.model=weights
        self.rows=deque(maxlen=61)
        self.displacement=0j
        self.travel=0.

    def step(self,t,fix,v,level):
        if not np.isfinite(t) or abs(t-self.t-.5)>1e-4:
            raise ValueError('Supply each half-second in order')
        q=np.asarray(fix,float)
        if q.shape!=(3,) or not np.isfinite(v):raise ValueError('Missing movement or wrong fix shape')
        self.rows.append((t,q.copy(),v,level))
        self.t=t
        self.displacement+=v
        self.travel+=abs(v)
        if not np.isfinite(q).all() or not 0.<q[-1]<=50.:return np.full(3,np.nan)
        times,gps,delta,floor=map(np.array,zip(*self.rows))
        i,x=features(times,gps,delta,self.ref,floor,self.index)
        if i[-1]!=len(times)-1:raise ValueError('Missing current report')
        # Restore start-relative terms after discarding older samples.
        z=complex(*q[:2])-self.ref
        x[-1,3]=max(0.,abs(z)-self.travel)
        x[-1,4]=abs(z-self.displacement)/max(5.,self.travel)
        estimate=np.expm1(infer(x[-1:],self.model)[0])
        if estimate>LIMIT:return np.full(3,np.nan)
        return np.array([*q[:2],max(estimate,q[-1])])
