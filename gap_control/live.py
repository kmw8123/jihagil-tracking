"""Attach the new navigation overlay to the intermittent Wi-Fi/magnetometer estimator."""
from signal_path.intermittent import IntermittentWalker
from .adaptive import Navigator


class Overlay:
    def __init__(self,base,t0,ref,pressure):
        self.base=base
        self.nav=Navigator(t0,ref,pressure,'selective')
        self.wifi=False
        self.position=None

    def step(self,t,v,level,corrected):
        self.position=self.nav.step(t,level,v,corrected,self.wifi)
        # Keep the old rendering path for paired checks, not as an input.
        return self.base.step(t,v,level,corrected)


class SparseWalker(IntermittentWalker):
    """BLE disabled. Use a radio-free prior and causal packets only."""
    def __init__(self,*,t0,ref,pressure,**kwargs):
        import numpy as np
        super().__init__(t0=t0,ref=ref,pressure=pressure,**kwargs)
        self.overlay=Overlay(self.layer.controller,t0,ref,np.isfinite(pressure))
        self.layer.controller=self.overlay

    def target(self,state,delta,p,rescue):
        self.overlay.wifi=not bool(self.use_field)
        return super().target(state,delta,p,rescue)

    def step(self,*args,**kwargs):
        self.previous=super().step(*args,**kwargs)
        return self.overlay.position.copy()
