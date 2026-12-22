"""Stateful corrections on top of the IMU/map tracker. No route or time labels."""
import numpy as np
from .stream import Walker
from .screen import Screen


class Navigator:
    """One feature row per half second. The map tracker supplies uncorrected XY.

    level is the current (optionally radio-corrected) floor. To use the trained
    magnetic-only arm in a permanent outage, initialize with the field grid and
    pass its magnetic feature rows. No floor interpolation or history rewrites.
    """
    def __init__(self,*,t0,ref,model):
        self.track=Walker(t0=t0,ref=ref,model=model)
        self.screen=Screen(t0,ref)

    def step(self,t,xy,level,v,x,present,*,registered=True):
        if np.shape(xy)!=(2,) or np.ndim(level)!=0:raise ValueError('Two coordinates and one level required')
        state=np.array([xy[0],xy[1],level],float)
        raw=self.track.step(t,state,v,x,present,registered=registered)
        return self.screen.step(t,v,raw['walk'])
