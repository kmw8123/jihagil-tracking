"""One-second state. Measurements at t become available only on a later call."""
from collections import deque
import numpy as np
from route_transfer.online import cap


def centre(z,h):
    # Density modes avoid averaging across distant but similar corridors.
    if len(z)==0 or not np.isfinite(z).all() or not np.isfinite(h).all() or h.sum()<=0:
        raise ValueError('No supported candidate')
    local=1./(1.+(abs(z[:,None]-z)/5.)**2)
    mass=local@h
    k=int(mass.argmax())
    w=h*local[k]
    return np.dot(z,w)/w.sum(),float(mass[k]/h.sum())


class Tracker:
    def __init__(self,origin,kind):
        self.kind=kind
        self.last=complex(origin)
        self.path=0j
        self.trail=deque([(0,0j)],maxlen=32)
        self.previous=deque(maxlen=6)
        self.residual=None
        self.gain=1.+0j
        self.adjustment=0j
        self.clock=0

    def update(self,event):
        t,z,q=event
        if (not 0<=t<=self.clock-1. or len(z)!=len(q) or not np.isfinite(z).all()
                or not np.isfinite(q).all() or np.any(q<0.) or np.any(q>1.)):
            raise ValueError('Unobservable or invalid scan')
        if self.clock-t>20. or not np.any(q>0.):
            return None
        when,past=zip(*self.trail,strict=True)
        observed=np.interp(t,when,past)
        delay=self.path-observed
        valid=q>0
        z=z[valid]
        q=q[valid]
        if self.kind=='nearest':
            return z[0]+delay
        if self.kind=='weighted':
            w=q**3
            return np.dot(w,z)/w.sum()+delay
        signal,compact=centre(z,q**2.5)
        if self.kind=='corrected':
            estimates=[]
            for then,before,anchor in self.previous:
                change=observed-before
                d=signal-anchor
                if (10.<=t-then<=30. and 7.<=abs(change) and 6.<=abs(d)
                        and .5<abs(d/change)<2.5):
                    estimates.append(d/change)
            if estimates:
                mean=np.mean(estimates)
                self.gain+=.25*(1.+cap(mean-1.,.9)-self.gain)
            self.previous.append((t,observed,signal))
        move=delay*self.gain
        if self.kind=='memory':
            # Earlier absolute fixes expressed relative to the current IMU position.
            self.previous.append((t,observed,signal))
            group=np.array([a+(observed-b) for v,b,a in self.previous if t-v<=15.])
            w=np.array([np.exp(-(t-v)/6.) for v,_,_ in self.previous if t-v<=15.])
            return centre(group,w)[0]+move
        projected=self.last+self.adjustment
        consensus=1./(1.+(abs(z+move-projected)/6.)**2)
        selected,concentration=centre(z,q**2.3*(.15+.85*consensus))
        trust=min(.96,.2+.45*q.max()+.38*compact)
        return projected+trust*(selected+move-projected)

    def tick(self,step,event=None):
        if not np.isfinite(step):
            raise ValueError('Nonfinite step')
        self.clock+=1
        self.path+=step
        self.trail.append((self.clock,self.path))
        self.adjustment=self.gain*step
        if event is not None and self.kind!='inertial':
            target=self.update(event)
            if target is not None:
                self.residual=target-self.last-self.adjustment
        move=self.adjustment
        if self.residual is not None:
            move=cap(self.adjustment+self.residual,3.)
            self.residual-=move-self.adjustment
        self.last+=move
        return self.last


def predict(z0,step,events,kind):
    tracker=Tracker(z0,kind)
    return np.array([tracker.tick(s,events.get(t)) for t,s in enumerate(step,start=1)])
