"""Streaming postprocessor. One update per half second, no future observations."""
from collections import deque
import numpy as np
from .model import NAMES


class Follow:
    def __init__(self,ref,wireless):
        self.positions = {k:complex(ref) for k in ('direct','guarded','control')}
        self.history = deque(maxlen=4)
        self.level = None
        self.wireless = wireless

    def step(self,step,local,cluster,level,fresh):
        if self.level!=level or not np.isfinite([local,cluster,level]).all():
            self.history.clear()
            self.level = level
        if not np.isfinite([local,cluster,level]).all():return {k:complex(np.nan,np.nan) for k in self.positions}
        if not np.isfinite(step):raise ValueError('Missing step input')
        moved = [(x+step,seen) for x,seen in self.history]
        votes = sum(present and abs(x-local)<=4. for x,present in moved)
        self.history = deque(moved,maxlen=4)
        self.history.append((local,fresh))
        near = abs(local-cluster)<=6.
        accepted = near or (self.wireless and fresh and votes>=3)
        targets = dict(direct=local,guarded=local if accepted else cluster,
                       control=local if near or self.wireless else cluster)
        for k,x in targets.items():
            last = self.positions[k]
            change = x-last if k=='control' else step+.35*(x-last-step)
            self.positions[k] = last+change*min(1.,1.5/max(1.e-9,abs(change)))
        return dict(self.positions)


def post(d,z,cluster,prob,wireless):
    service = Follow(d['ref'].item(),wireless)
    data = {k:cluster.copy() for k in service.positions}
    x = cluster[:,0]+1j*cluster[:,1]
    valid = np.isfinite(cluster).all(1)
    for i,(step,local,c,f,p) in enumerate(zip(d['v'],z[:,NAMES.index('local')],x,
                                            cluster[:,2],prob,strict=True)):
        out = service.step(step,local,c,f, bool(p.sum()>0.))
        if valid[i]:
            for k,v in out.items():data[k][i,:2] = v.real,v.imag
    return data
