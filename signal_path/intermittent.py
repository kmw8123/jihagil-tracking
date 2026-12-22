"""Experimental intermittent Wi-Fi adapter. Use with BLE disabled and a radio-free level prior."""
import numpy as np
from walking_signal.stream import Grid
from walking_signal.fit import causal
from corridor_bank.model import Bank
from corridor_bank.controller import Controller
from walking_signal.screen import Screen
from .live import StationWalker


class IntermittentWalker(StationWalker):
    """Use the field model when current Wi-Fi features disappear.

    level, IMU and absolute XY priors must not come from cached full coverage results.
    The original adaptive output remains available for the no-correction comparison.
    """
    def __init__(self,*,field,t0,ref,**kwargs):
        super().__init__(t0=t0,ref=ref,**kwargs)
        self.field_model=Grid(field)
        self.field_width=self.field_model.width-12
        if self.field_width<3 or self.field_width>=self.base.width-12:
            raise ValueError('Unexpected magnetic features')
        pts=np.vstack([self.base.pts,self.field_model.pts])
        self.evidence=Bank(pts,self.bank.index)
        self.layer.pts=pts.copy()
        self.fallback_control=Controller(t0,ref,'adaptive')
        self.fallback_view=Screen(t0,ref)

    def target(self,state,delta,p,rescue):
        # Only the combined observation grid changes. The two trained classifiers
        # and gyro rescue retain their own unmodified column orders.
        if self.use_field:
            p=np.r_[np.zeros_like(p),self.field_mass]
        else:
            p=np.r_[p,np.zeros(len(self.field_model.pts))]
        original=self.base.pts
        bank=self.bank
        try:
            self.bank=self.evidence
            self.base.pts=self.evidence.pts
            z,v=super().target(state,delta,p,rescue)
        finally:
            self.base.pts=original
            self.bank=bank
        level=state[2] if np.isfinite(state).all() else np.nan
        core=self.fallback_control.step(self.t,v,level,z)
        self.without_shift=self.fallback_view.step(self.t,v,core)
        return z,v

    def step(self,t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,fallback_event,atlas_event):
        x=np.asarray(x,float)
        n=self.field_width
        if x.shape!=(self.base.width-12,) or (len(x)-n)%2:
            raise ValueError('Unexpected observation schema')
        row=x[n:n+(len(x)-n)//2]
        if np.any(row[-6:]!=0.):raise ValueError('BLE must be disabled in this profile')
        self.use_field=not np.any(row>0.)
        if self.use_field:
            hist=np.asarray((list(self.steps)+[v])[-20:],complex)
            motion=causal(np.empty((len(hist),0)),hist,'field')[-1]
            self.field_mass=self.field_model.probability(np.r_[x[:n],motion],mag_ok)
        return super().step(t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,fallback_event,atlas_event)
