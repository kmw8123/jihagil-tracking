"""Average only relative displacements on the same level before the rate controller."""
from collections import deque
import numpy as np
from stable_level.policy import debounce
from .prepare import cache,load,signals,display,score,verify,checksum,evaluate,HERE,ROOT


class Shift:
    def __init__(self):
        self.level=None
        self.rows=deque(maxlen=8)

    def step(self,level,x,y,take):
        if not np.isfinite(level) or take or self.level!=level:self.rows.clear()
        self.level=level
        if take or not np.isfinite(level):return 0j,0j,0j
        if not np.isfinite(x) or not np.isfinite(y):raise ValueError('Shift must be finite')
        self.rows.append((x,y))
        a,b=map(np.asarray,zip(*self.rows))
        weight=np.exp(-.22*np.arange(len(a))[::-1])
        weight/=weight.sum()
        direct=a@weight
        combined=.5*((a+b)@weight)
        coherence=abs(combined)/max(1.e-8,.5*((abs(a)+abs(b))@weight))
        return direct,combined,combined*coherence


def select(d,raw,c):
    s=Shift()
    lvl=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    u=np.array([s.step(*a) for a in zip(lvl,c['augmented'],c['direct'],d['take'],strict=True)])
    return dict(mean=raw+u[:,0],mixed=raw+u[:,1],half=raw+.5*u[:,1],stable=raw+u[:,2],
                slight=raw+.25*u[:,1])


def delay(d,path):
    v=path.copy()
    if bool(d['pressure']):v[:,2]=debounce(v[:,2])
    return v


def one(job):
    d=signals(job)
    base=load(cache(job))
    c=load(cache(job,'scores'))
    proposed=select(d,base['raw'],c)
    paths={k:display(d,v) for k,v in proposed.items()}
    paths.update(load(cache(job,'mix')))
    paths.update(level=base['view'])
    return score(job,d,dict(prior=base['view'],**{k:delay(d,v) for k,v in paths.items()}))


def lock():
    return {n:checksum(ROOT/n) for n in ('signal_path/sequence.py','signal_path/SEQUENCE.md',
         'signal_path/validation_lock.json','stable_level/policy.py','stable_level/live.json')}


if __name__=='__main__':
    verify(HERE/'sequence_lock.json',lock())
    verify(HERE/'sequence.json',evaluate(one))
