"""The magnetic add-on accepts one set of processed IMU features per tick."""
from collections import deque
import numpy as np
from . import memory, sequence


class Stream:
    """Fit and atlas are static. Keep no full journey or future sensor values."""
    def __init__(self,bank,trees):
        self.trees = trees
        self.index = {}
        for f in range(4):
            ref = bank.level(f)
            self.index[f] = (ref,tuple(sequence.compact(ref.trail,k).astype(float)
                                       for k in (True,False)))
        self.recent = deque(maxlen=80)
        self.peaks = deque(maxlen=19)
        self.screen = memory.Blend()
        self.floor = None
        self.distance = 0.
        self.start = 0.

    def match(self,level):
        ref,keys = self.index[level]
        z,p = np.zeros((1,32),complex),np.zeros((1,32))
        if not len(ref.z) or self.distance-self.start<sequence.LAGS[-1]:
            return z,p
        fields,relative,heading,q = [np.asarray(u) for u in zip(*self.recent,strict=True)]
        trail = sequence.profile(fields,relative,heading,q)
        if not len(trail.tick) or trail.tick[-1]!=len(self.recent)-1:
            return z,p
        x = trail.select(slice(-1,None))
        j = np.unique(np.concatenate([sequence.nearest(sequence.compact(x,k),key,24)[0]
                                     for k,key in zip((True,False),keys,strict=True)]))
        feats = sequence.features(x,ref.trail,np.zeros(len(j),int),j)
        score = self.trees.predict(feats).clip(0.,1.)
        idx = np.argsort(-score,kind='stable')[:32]
        z[0,:len(idx)] = ref.z[j[idx]]
        p[0,:len(idx)] = score[idx]
        return z,p

    def tick(self,field,relative,heading,quality,velocity,view,age):
        if (np.shape(field)!=(6,) or np.shape(view)!=(3,) or np.isnan(age) or age<0.
            or not np.isfinite([relative,heading,quality,velocity]).all()):
            raise ValueError('Invalid inputs')
        self.recent.append((np.array(field,copy=True),relative,heading,quality))
        self.distance += abs(relative)
        if not np.isfinite(view).all():
            self.floor = None
            self.screen = memory.Blend()
            return np.full(3,np.nan)
        level = view[2]
        if level not in self.index:
            raise ValueError('Unknown floor')
        if level!=self.floor:
            self.peaks.clear()
            self.start = self.distance
            self.floor = level
        z,p = self.match(level)
        hyp,mass = memory.clusters(z,p,np.zeros_like(p))
        self.peaks.append((hyp[0],mass[0],level,velocity))
        loc,weight = memory.consensus(*(np.asarray(u) for u in zip(*self.peaks,strict=True)))
        return self.screen.step(view,age,velocity,loc[-1],weight[-1])
