"""Live interface for half-second updates from an existing motion tracker."""
from collections import deque
import numpy as np
from .advantage import HISTORY,decide
from .glide import Glide

INPUTS=('screen','level','goal','active','take','fix')


class Live:
    """Keep at most 32 frames. Each correction is relative to the unmodified screen."""
    def __init__(self,models):
        self.models=models
        self.history=deque(maxlen=HISTORY)
        self.display=Glide()

    def step(self,screen,level,goal,active,take,fix):
        # No callback this tick is four NaNs. Do not repeat the previous packet.
        s=np.asarray(screen,float)
        r=np.asarray(fix,float)
        if s.shape!=(3,) or r.shape!=(4,) or not np.isfinite(active):
            raise ValueError('Invalid display or radio measurement')
        self.history.append((s.copy(),level,goal,active,bool(take),r.copy()))
        batch={k:np.asarray(items) for k,items in zip(INPUTS,zip(*self.history),strict=True)}
        z,g=decide(batch,self.models)
        return self.display.update(s,active,z[-1],g[-1],take or level!=s[2])
