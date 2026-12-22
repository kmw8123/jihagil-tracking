"""Supplemental display state for a surveyed three-level site without pressure."""
from collections import deque
import numpy as np
from level_evidence.continuity.policy import inputs,FIELDS
from level_evidence.continuity.guard import Decision


class Connector:
    """Retain an early floor during a continuing ascent or descent with positive local support."""
    def __init__(self,policy):
        if policy not in ('original','continue','supported','moving'):
            raise ValueError('Unknown connector profile')
        self.policy=policy
        self.decision=Decision('sustained')
        self.active=None
        self.base=None
        self.history=deque(maxlen=32)

    def transition(self,base,valid,best,score,approach,change,sign,count):
        if not valid or self.base!=base:
            self.active=None
            self.base=base if valid else None
        leads=best==base+sign and sign!=0
        if self.policy=='moving':change=change and leads and self.active!=count
        self.active=count
        out=self.decision.step(base,valid,best,score,approach,change,sign,count)
        # Allow a confirmed early level to bridge to the primary estimator for the
        # rest of its event, while independent evidence still favours that level.
        gate=self.decision.guard
        if out!=base and valid and self.policy!='original':
            if leads and score[int(out)]>score[int(base)]:
                gate.limit=max(gate.limit,gate.age+2)
            elif self.policy=='supported' and score[int(out)]>score[int(base)]:
                gate.limit=max(gate.limit,gate.age+2)
            gate.limit=min(gate.limit,32)
        if not valid or self.decision.age==0:gate.limit=16
        return out

    def step(self,sample):
        item={k:np.array(sample[k],copy=True) for k in FIELDS}
        self.history.append(item)
        rows={k:np.asarray([r[k] for r in self.history]) for k in FIELDS}
        _,ok,best,s,vote=inputs(rows)
        return self.transition(sample['level'],ok[-1],best[-1],s[-1],vote['anchored'][-1],
                               vote['transition'][-1],sample['pending'],sample['count'])


def levels(row,key):
    _,ok,best,s,vote=inputs(row)
    m=Connector(key)
    return np.array([m.transition(*a) for a in zip(row['level'],ok,best,s,vote['anchored'],
        vote['transition'],row['pending'],row['count'],strict=True)])
