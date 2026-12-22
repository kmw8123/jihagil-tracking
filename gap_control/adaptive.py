"""Route-independent pursuit delay for weak reception. Inputs are online proposal samples."""
from collections import deque
import numpy as np
from corridor_bank.controller import Controller
from walking_signal.screen import Screen
from stable_level.display import FloorDisplay

VARIANTS=('selective','resume','consensus','direction')


class Navigator:
    """Radio availability, elapsed distance and agreement of recent IMU-aligned targets."""
    def __init__(self,t0,ref,pressure,policy):
        if policy not in VARIANTS:raise ValueError('Unknown policy')
        self.policy=policy
        self.rate=Controller(t0,ref,'adaptive')
        self.screen=Screen(t0,ref)
        self.floor=FloorDisplay(pressure)
        self.level=None
        self.recent=deque(maxlen=40)
        self.radio=deque(maxlen=24)
        self.last=t0
        self.rejected=False

    def step(self,t,level,v,z,radio):
        ok=np.isfinite(level)
        if (not np.isfinite(t) or abs(t-self.last-.5)>.0001 or not np.isfinite(v) or
                (ok and not np.isfinite(z)) or not isinstance(radio,(bool,np.bool_))):
            raise ValueError('Expected a valid half-second sample')
        self.last=t
        self.radio.append(radio)
        if not ok or self.level!=level:self.recent.clear()
        self.level=level
        self.rejected=False
        if ok:
            predicted=self.rate.pos+v
            error=z-predicted
            dense=sum(self.radio)>=.5*len(self.radio)
            history=self.recent
            if not dense and abs(error)>5.:
                n=1
                offset=z
                step=v
                weight=1.
                # Reproject hypotheses backward, tracking target motion even across short spikes.
                for idx,(old,prev,seen) in enumerate(reversed(history),1):
                    offset-=step
                    step=prev
                    if abs(offset-old)<=4.:
                        if n==idx:n+=1
                        weight+=np.exp(-idx/12.)*(2. if seen else 1.)
                required=min(12,2+int(abs(error)/4.))
                if radio:required=max(2,required//2)
                if self.policy=='selective':
                    accept=n>=required
                elif self.policy=='resume':
                    accept=radio or n>=required
                elif self.policy=='consensus':
                    accept=radio or n>=required or weight>=min(6.,.75*required)
                else:
                    # Independent support over the past 20s. Resist large contradictions
                    # with recent inertial motion unless the proposed correction persists.
                    agree=0.
                    oldpos,zstep=predicted,v
                    for idx,(old,prev,seen) in enumerate(reversed(history),1):
                        oldpos-=zstep
                        zstep=prev
                        if abs(oldpos-old)<=4.:
                            agree+=np.exp(-idx/12.)*(2. if seen else 1.)
                    accept=(radio or n>=required or (weight>=3. and weight>agree))
                self.rejected=not accept
            history.append((z,v,radio))
            if self.rejected:z=predicted+error*(.16/abs(error))
        state=self.rate.step(t,v,level,z)
        return self.floor.screen(self.screen.step(t,v,state))


def replay(d,policy):
    levels=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    nav=Navigator(d['start'][0],d['ref'].item(),bool(d['pressure']),policy)
    path=[];paused=[]
    for args in zip(d['t'],levels,d['active'],d['z'],d['radio'],strict=True):
        path.append(nav.step(*args))
        paused.append(nav.rejected)
    view=np.stack(path)
    np.testing.assert_array_equal(view[:,2],d['view'][:,2])
    return view,np.array(paused)
