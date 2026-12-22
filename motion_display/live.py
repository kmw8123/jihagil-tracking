"""Attach the horizontal filter before optional screen-specific floor evidence."""
import numpy as np
from .screen import Follow,confidence
from .gentle import Gentle,OPTIONS


class Overlay:
    def __init__(self,live,t0,start,policy):
        self.tracker=live
        self.base=live.screen
        self.follower=Gentle(t0,start,policy) if policy in OPTIONS else Follow(t0,start,policy)

    def step(self,t,level,v,z,radio):
        state=self.base.step(t,level,v,z,radio)
        base=complex(*state[:2])
        zc,w=self.tracker.location,self.tracker.weight
        mass,here=confidence(z,base,zc,w)
        value=self.follower.step(t,level,v,z,base,self.base.rejected or not w.any(),mass,here)
        return np.array([value.real,value.imag,state[2]])


def view(*,t0,start,policy='along',**kwargs):
    from route_lattice.viewer import PathView
    result=PathView(t0=t0,start=start,policy='ramp',**kwargs)
    result.xy.screen=Overlay(result.xy,t0,start,policy)
    return result
