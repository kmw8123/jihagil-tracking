"""Optional downstream display. Original and adaptive positions use the same input tick."""
import numpy as np
from walking_signal.screen import Screen
from .live import CorridorTracker
from .controller import Controller


class AdaptiveTracker(CorridorTracker):
    """Same step arguments as CorridorTracker. Use original to audit the unmodified display."""
    def __init__(self,*,t0,ref,**kwargs):
        super().__init__(t0=t0,ref=ref,**kwargs)
        self.controller=Controller(t0,ref,'adaptive')
        self.viewer=Screen(t0,ref)
        self.original=None

    def target(self,state,delta,p,rescue):
        z,v=super().target(state,delta,p,rescue)
        # Parent advances its clock before requesting the target for this tick.
        level=state[2] if np.isfinite(state).all() else np.nan
        x=self.controller.step(self.t,v,level,z)
        self.adaptive=self.viewer.step(self.t,v,x)
        return z,v

    def step(self,*args,**kwargs):
        self.original=super().step(*args,**kwargs)
        return self.adaptive.copy()
