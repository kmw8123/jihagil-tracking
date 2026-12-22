"""Bounded-memory map-score stage. The upstream IMU evidence model supplies causal summaries."""
from collections import deque
import numpy as np
from .guard import Decision
from .policy import FIELDS,inputs


class GuardedLive:
    def __init__(self,policy):
        self.history=deque(maxlen=32)
        self.decision=Decision(policy)

    def step(self,**sample):
        item={k:np.array(sample[k],copy=True) for k in FIELDS}
        rows=(list(self.history)+[item])[-32:]
        m={k:np.asarray([q[k] for q in rows]) for k in FIELDS}
        _,ok,best,scores,votes=inputs(m)
        self.history.append(item)
        return self.decision.step(sample['level'],ok[-1],best[-1],scores[-1],
            votes['anchored'][-1],votes['transition'][-1],sample['pending'],sample['count'])
