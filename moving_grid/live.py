"""Incremental phone-only magnetic features, neural posterior, grid and screen at 2 Hz."""
from collections import deque
import numpy as np
from . import decision,field,generate as g


class PhoneTracker:
    def __init__(self,grid,net):
        if net['A'].shape[0]!=182 or len(net['centres'])!=grid.channels:
            raise ValueError('Expected a matching motion-only network')
        self.net=net
        self.memory=field.Memory(grid)
        self.view=decision.Screen()
        # Extra sentinel before 40 s avoids turning a stale sample into a current one.
        self.history=deque(maxlen=82)
        self.last=None

    def tick(self,t,mag,valid,v,prior):
        b=np.asarray(prior,float)
        m=np.asarray(mag)
        if (not isinstance(valid,(bool,np.bool_)) or not np.isscalar(t) or
                not np.isscalar(v) or not np.isfinite([t,v]).all() or
                b.shape!=(3,) or (np.isfinite(b).any() and not np.isfinite(b).all())
                or m.shape!=(3,) or (valid and not np.isfinite(m).all()) or
                (self.last is not None and abs(t-self.last-.5)>1.e-6)):
            raise ValueError('Expected the next 500 ms sample')
        self.last=t
        self.history.append((m.copy(),bool(valid),v,b[2]))
        m,ok,s,l=(np.asarray(values) for values in zip(*self.history,strict=True))
        q=g.learn.h.shape(dict(mag=m,valid=ok),s,l,np.array([len(s)-1]))
        d=q['disp']
        x=np.column_stack((q['direction']*3.,q['ab']*3.,q['variation']*4.,q['seen']*.28,
                           np.c_[d.real,d.imag]/20.,np.array([[v.real,v.imag]])*1.5)).astype('f')
        p=g.learn.network.forward(x,self.net)[-1]
        obs=self.memory.grid.encode_block(p)[0]
        weight=self.memory.tick(obs,v,False)
        if not np.isfinite(b).all():
            self.view.tick(b,v,0j,0.)
            return None
        z,_,features=field.decode(self.memory.grid,weight,obs,b[2],complex(*b[:2]))
        fraction=decision.deterministic(features.astype('f')[None])[0]
        point=self.view.tick(b,v,z,fraction)
        return np.array([point.real,point.imag,b[2]])
