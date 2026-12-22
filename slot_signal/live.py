"""Online downstream navigation with at most thirty seconds of motion history."""
from collections import deque
import numpy as np
from walking_signal.stream import Grid
from walking_signal.fit import causal
from walking_signal.screen import Screen
from vertical_stride.stream import StrideStream
from causal_audit.isolated import isolated
from .features import context
from .orbit_fit import features
from .orbit import alternatives,missing


class SurveyTracker:
    """Input contains the sensor aggregates for the latest half-second only.

    event is the peak vector for this interval in the private training slot order.
    This layer does not require a radio source address or a destination.
    """
    def __init__(self,*,t0,ref,pressure,base,radio=None,backup=None,policy='half_full'):
        if policy not in ('half_full','turn','free','keep'):raise ValueError('Unknown backup')
        self.policy=policy
        self.base=Grid(base)
        self.radio=Grid(radio) if radio is not None else None
        self.backup=Grid(backup) if backup is not None else None
        self.n=0 if self.radio is None else (self.radio.width-self.base.width)//2
        for model in (self.radio,self.backup):
            if model is not None:np.testing.assert_array_equal(model.pts,self.base.pts)
        if self.backup and (self.n==0 or self.backup.width!=2*self.n+6):raise ValueError('Inconsistent backup')
        self.last=self.t=float(t0)
        self.pos=complex(ref)
        self.steps=deque(maxlen=20)
        self.history=deque(maxlen=61)
        self.events=deque(maxlen=21)
        self.field=deque(maxlen=8)
        self.screen=Screen(t0,ref)
        self.stride=StrideStream(pressure)

    def step(self,t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,*,registered=True):
        if not np.isfinite(t) or abs(t-self.t-.5)>1.e-4:raise ValueError('Expected half-second step')
        state=np.array(state,float,copy=True)
        x=np.asarray(x,float)
        event=np.array(event,'f4',copy=True)
        if state.shape!=(3,) or x.shape!=(self.base.width-12,) or not np.isfinite(v):
            raise ValueError('State, signal or displacement')
        if event.shape!=(self.n,) or not np.isfinite(event).all() or np.any(event<0):
            raise ValueError('Bad half-second radio vector')
        hist=np.array((list(self.steps)+[v])[-20:],complex)
        extra=causal(np.empty((len(hist),0)),hist,'combined')[-1]
        row=np.r_[x,extra]
        p=self.base.probability(row,ok)
        b=np.zeros_like(p)
        if self.radio is not None:
            r,usable=context(np.asarray((list(self.events)+[event])[-21:]))
            if usable[-1]:
                p=.5*(p+self.radio.probability(np.r_[r[-1],row],True))
                if self.backup is not None and self.policy!='half_full':
                    a=features(row[None,:],r[-1:])
                    b=self.backup.probability(a[0],True)
        delta=self.stride.advance(imu,turn,valid,pressure,v)
        self.t=t
        self.steps.append(v)
        self.events.append(event)
        self.field.append(bool(mag_ok))
        self.history.append((state.copy(),delta,p,b))
        if np.isfinite(state).all():
            z=complex(*state[:2])
            if registered:
                path,motion,prob,aux=map(np.array,zip(*self.history))
                use=self.backup is not None and self.policy!='half_full' and missing(self.field)[-1]
                if use:
                    a,good,adjust=alternatives(path,motion,self.base.pts,aux)[self.policy]
                    use=bool(good[-1])
                if use:
                    z=a[-1]
                    delta=adjust[-1]
                else:
                    args=(dict(prior=path,v=motion),self.base.pts,prob,np.array([len(path)-1]))
                    z=isolated(*args)[0]
            estimate=self.pos+delta
            error=z-estimate
            dest=estimate+.75/(1.+abs(error)/5.)*error
            jump=dest-self.pos
            self.pos+=jump*min(1.,3.*(t-self.last)/max(abs(jump),1.e-9))
            self.last=t
            state[:2]=self.pos.real,self.pos.imag
        return self.screen.step(t,delta,state)
