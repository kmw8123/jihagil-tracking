"""Causal tracker from half-second motion and survey observations, without label inputs."""
from collections import deque
import numpy as np
from heading_rescue.live import RescueRadio
from slot_signal.live import SurveyTracker,causal,context,isolated
from .model import Bank
from .predict import proposal,fuse


class CorridorTracker(SurveyTracker):
    """Keep the prior's step calibration, 3 m/s display cap and UI smoothing.

    Pass a private radio vector in the registered main and backup models' respective
    column orders. Neither a future route nor a reference position is read here.
    """
    def __init__(self,*,t0,ref,pressure,base,radio,backup,index,net,require_current=True):
        super().__init__(t0=t0,ref=ref,pressure=pressure,base=base,radio=radio)
        np.testing.assert_array_equal(backup[1],self.base.pts)
        self.rescue=RescueRadio(backup,t0)
        self.bank=Bank(self.base.pts,index)
        self.net=net
        self.require_current=bool(require_current)
        self.history=deque(maxlen=61)

    def target(self,state,delta,p,rescue):
        z,use,adjust=rescue
        self.history.append((state.copy(),delta,p))
        if not np.isfinite(state).all() or use:
            self.bank.clear()
            return (z,adjust) if use else (0j,delta)
        path,motion,prob=map(np.asarray,zip(*self.history))
        i=np.array([len(path)-1])
        grid=self.base.pts
        raw=isolated(dict(prior=path,v=motion),grid,prob,i)
        h,_,_=self.bank.advance(state,delta,p,raw[0])
        d=dict(prior=path,delta=motion,p=prob,pts=grid,z=np.full(len(path),raw[0]),
               take=np.zeros(len(path),bool))
        a,b,c=proposal(d,self.net,i)
        return fuse(raw,h,a,b,c)['supported'][0],delta

    def step(self,t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,fallback_event):
        if not np.isfinite(t) or abs(t-self.t-.5)>1.e-4:raise ValueError('Expected half-second step')
        state=np.array(state,float,copy=True)
        x=np.asarray(x,float)
        event=np.array(event,'f4',copy=True)
        fallback_event=np.asarray(fallback_event,'f4')
        if state.shape!=(3,) or x.shape!=(self.base.width-12,) or not np.isfinite(v) or not np.isfinite(turn):
            raise ValueError('State, signal or displacement')
        for row,n in [(event,self.n),(fallback_event,self.rescue.size)]:
            if row.shape!=(n,) or not np.isfinite(row).all() or np.any(row<0):
                raise ValueError('Bad half-second radio vector')
        hist=np.array((list(self.steps)+[v])[-20:],complex)
        extra=causal(np.empty((len(hist),0)),hist,'combined')[-1]
        row=np.r_[x,extra]
        p=self.base.probability(row,ok)
        r,usable=context(np.asarray((list(self.events)+[event])[-21:]))
        if usable[-1] and (ok or not self.require_current):
            p=.5*(p+self.radio.probability(np.r_[r[-1],row],True))
        delta=self.stride.advance(imu,turn,valid,pressure,v)
        # A valid level alone does not preserve the prior across a lost horizontal fix.
        level=state[2] if np.isfinite(state).all() else np.nan
        rescue=self.rescue.step(t,level,turn,abs(v),abs(delta),fallback_event,mag_ok)
        self.t=t
        self.steps.append(v)
        self.events.append(event)
        z,delta=self.target(state,delta,p,rescue)
        if np.isfinite(state).all():
            estimate=self.pos+delta
            error=z-estimate
            dest=estimate+.75/(1.+abs(error)/5.)*error
            jump=dest-self.pos
            self.pos+=jump*min(1.,3.*(t-self.last)/max(abs(jump),1.e-9))
            self.last=t
            state[:2]=self.pos.real,self.pos.imag
        return self.screen.step(t,delta,state)
