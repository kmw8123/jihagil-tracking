"""Presentation smoothing with zero intentional lag on the IMU motion component."""
import numpy as np


class Screen:
    def __init__(self,t0,ref):
        self.t=float(t0)
        self.pos=complex(ref)
        self.level=None
        self.unavailable=False

    def step(self,t,v,state):
        state=np.asarray(state,float)
        dt=t-self.t
        if not np.isfinite(dt) or dt<=0 or not np.isfinite(v) or state.shape!=(3,):
            raise ValueError('Invalid screen tick')
        self.t=t
        if not np.isfinite(state).all():
            self.unavailable=True
            return np.full(3,np.nan)
        target=complex(*state[:2])
        old=self.pos
        reset=self.unavailable or self.level!=state[2]
        self.unavailable=False
        self.level=state[2]
        propagated=old+v
        gain=1. if reset else -np.expm1(-dt/.75)
        delta=propagated+gain*(target-propagated)-old
        self.pos+=delta*min(1.,3.*dt/max(abs(delta),1.e-9))
        return np.array([self.pos.real,self.pos.imag,self.level])


def smooth(d,states):
    viewer=Screen(d['start'][0],d['ref'].item())
    return np.stack([viewer.step(t,v,a) for t,v,a in zip(d['t'],d['v'],states,strict=True)])
