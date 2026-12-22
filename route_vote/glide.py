"""A causal display controller. Repeated consistent innovations allow faster corrections."""
import math
import numpy as np


class Glide:
    def __init__(self,t0,ref,mode):
        if mode not in ('cap','single','adaptive'):raise ValueError('Display policy')
        self.mode=mode
        self.t=float(t0)
        self.pos=complex(ref)
        self.level=None
        self.last=None

    def advance(self,t,v,level,target):
        dt=t-self.t
        if not np.isfinite(dt) or abs(dt-.5)>1.e-4 or not np.isfinite(v):
            raise ValueError('Missing time tick or IMU step')
        self.t=t
        if not np.isfinite(target) or not np.isfinite(level):
            self.level=self.last=None
            return np.full(3,np.nan)
        estimate=self.pos+v
        innovation=target-estimate
        if self.mode=='cap':
            goal=target
        elif self.mode=='single':
            goal=estimate+(-math.expm1(-dt/.75))*innovation
        else:
            # A sudden change is attenuated, a consistent correction follows the step.
            quality=0.
            if self.level==level and self.last is not None:
                gap=abs(target-self.last-v)
                quality=1./(1.+(gap/1.5)**2)
            gain=.12+.68*quality
            goal=estimate+gain*innovation
        move=goal-self.pos
        self.pos+=move*min(1.,3.*dt/max(abs(move),1.e-9))
        self.level=level
        self.last=target
        return np.array([self.pos.real,self.pos.imag,level])


def show(d,z,mode):
    screen=Glide(d['start'][0],d['ref'].item(),mode)
    view=np.where(np.isfinite(d['prior']).all(1),z,complex(np.nan))
    return np.stack([screen.advance(t,v,f,q) for t,v,f,q in
        zip(d['t'],d['v'],d['prior'][:,2],view,strict=True)])
