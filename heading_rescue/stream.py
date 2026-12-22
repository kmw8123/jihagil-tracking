"""Bounded-memory registration. Inputs are one level-filtered radio center and one step."""
from collections import deque
import numpy as np
from .model import register,relative


class History:
    def __init__(self):
        self.level=None
        self.rows=deque(maxlen=49)

    def push(self,level,turn,length,center,usable):
        if not np.isfinite(turn) or not np.isfinite(length) or length<0:
            raise ValueError('Invalid step')
        if not np.isfinite(level):
            self.rows.clear()
            self.level=None
            return 0j,False,0j
        if usable and not np.isfinite(center):raise ValueError('Invalid center')
        if self.level!=level:self.rows.clear()
        self.level=level
        self.rows.append((float(turn),float(length),complex(center) if usable else 0j,bool(usable)))
        angles,steps,z,ok=map(np.asarray,zip(*self.rows))
        v=relative(angles,steps)
        targets,ready,motion=register(v,z,ok,np.zeros(len(v),int))
        return targets[-1],bool(ready[-1]),motion[-1]

class GapHistory:
    """One half-second input for the rescue branch. Geometry and probability use the same cell order."""
    def __init__(self,points):
        self.points=np.array(points,float,copy=True)
        if (self.points.ndim!=2 or self.points.shape[1]!=3 or len(self.points)<6 or
                not np.isfinite(self.points).all()):
            raise ValueError('Expected at least six finite cells')
        # 6 history ticks for each of the two center calculations, 23 for turn,
        # at most 16 ticks bridged, up to 6 ticks for coasting and one current row.
        self.rows=deque(maxlen=61)

    def push(self,level,turn,length,prob,mag_available):
        from slot_signal.orbit import missing
        from .gap import versions
        p=np.array(prob,float,copy=True)
        if (not np.isfinite(turn) or not np.isfinite(length) or length<0 or
                p.shape!=(len(self.points),) or not np.isfinite(p).all() or np.any(p<0.)):
            raise ValueError('Invalid sensor observation')
        self.rows.append((level,float(turn),float(length),p,bool(mag_available)))
        levels,turns,lengths,probs,mag=map(np.asarray,zip(*self.rows))
        if not missing(mag)[-1] or not np.isfinite(level):
            return 0j,False,0j
        path=np.column_stack([np.zeros((len(levels),2)),levels])
        delta=relative(turns,lengths)
        z,ok,v=versions(path,delta,self.points,probs)['hold']
        return z[-1],bool(ok[-1]),v[-1]
