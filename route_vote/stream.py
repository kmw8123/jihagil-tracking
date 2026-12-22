"""Half-second streaming replay of the corrected position. No route, labels or future signals."""
from collections import deque
import numpy as np
from walking_signal.stream import Grid
from walking_signal.fit import causal
from walking_signal.screen import Screen
from vertical_stride.stream import StrideStream
from causal_audit.isolated import isolated



class Tracker:
    def __init__(self,*,t0,ref,model,pressure):
        self.grid=Grid(model)
        self.last=self.t=float(t0)
        self.pos=complex(ref)
        self.steps=deque(maxlen=20)
        self.rows=deque(maxlen=61)
        self.screen=Screen(t0,ref)
        self.stride=StrideStream(pressure)

    def step(self,t,state,v,x,present,imu,turn,valid,pressure,*,registered=True):
        if not np.isfinite(t) or abs(t-self.t-.5)>1.e-4:raise ValueError('Expected half-second step')
        state=np.array(state,dtype=float,copy=True)
        x=np.asarray(x,float)
        if state.shape!=(3,) or x.shape!=(self.grid.width-12,) or not np.isfinite(v):
            raise ValueError('Check state, feature width and motion')
        # Grid training uses the original displacement, before the vertical correction.
        hist=np.array((list(self.steps)+[v])[-20:],complex)
        extra=causal(np.empty((len(hist),0)),hist,'combined')[-1]
        p=self.grid.probability(np.r_[x,extra],present)
        delta=self.stride.advance(imu,turn,valid,pressure,v)
        self.t=t
        self.steps.append(v)
        self.rows.append((state.copy(),delta,p))
        if np.isfinite(state).all():
            z=complex(*state[:2])
            if registered:
                path,motion,prob=map(np.array,zip(*self.rows))
                args=(dict(prior=path,v=motion),self.grid.pts,prob,np.array([len(path)-1]))
                z=isolated(*args)[0]
            estimate=self.pos+delta
            error=z-estimate
            dest=estimate+.75/(1.+abs(error)/5.)*error
            jump=dest-self.pos
            self.pos+=jump*min(1.,3.*(t-self.last)/max(abs(jump),1.e-9))
            self.last=t
            state[:2]=self.pos.real,self.pos.imag
        return self.screen.step(t,delta,state)
