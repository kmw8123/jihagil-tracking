"""Real-time backup branch for orbital radio grids. All inputs correspond to the current tick."""
from collections import deque
import numpy as np
from walking_signal.stream import Grid
from walking_signal.fit import causal
from slot_signal.features import context
from slot_signal.orbit_fit import features
from .model import relative
from .stream import GapHistory


class RescueRadio:
    """Return (target, active, displacement) ahead of display smoothing."""
    def __init__(self,orbit,t0):
        self.grid=Grid(orbit)
        self.size=(self.grid.width-6)//2
        if self.size<2 or self.size*2+6!=self.grid.width:
            raise ValueError('Expected an orbit grid')
        self.tracker=GapHistory(self.grid.pts)
        self.motion=deque(maxlen=20)
        self.events=deque(maxlen=21)
        self.t=float(t0)

    def step(self,t,level,turn,raw_length,corrected_length,event,mag_ok):
        if not np.isfinite(t) or abs(t-self.t-.5)>1.e-4:
            raise ValueError('Expected the next half-second')
        if (not np.isfinite(turn) or not np.isfinite(raw_length) or raw_length<0 or
                not np.isfinite(corrected_length) or corrected_length<0):
            raise ValueError('Invalid motion')
        event=np.array(event,'f4',copy=True)
        if event.shape!=(self.size,) or not np.isfinite(event).all() or np.any(event<0):
            raise ValueError('Bad radio event')
        self.motion.append((turn,raw_length))
        self.events.append(event)
        self.t=t
        r,ready=context(np.asarray(self.events))
        v=relative(*np.asarray(self.motion).T)
        x=causal(np.empty((len(v),0)),v,'combined')
        row=features(x[-1:],r[-1:])[0]
        probability=self.grid.probability(row,ready[-1])
        return self.tracker.push(level,turn,corrected_length,probability,mag_ok)
