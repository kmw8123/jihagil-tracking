"""Causal floor evidence over a local map. All windows end at the current observation."""
from collections import deque
import numpy as np
from floors.model import smooth

POLICIES=('anchored','early','movement','spatial','transition')
FIELDS=('level','valid','pending','count','early','motion','mass','local','wifi','mag')


def inputs(row):
    n=len(row['level'])
    if not n or any(len(row[k])!=n for k in FIELDS):
        raise ValueError('Inconsistent sensor clock')
    for k in ('motion','mass','local','wifi','mag'):
        if row[k].shape!=(n,3) or not np.isfinite(row[k]).all():
            raise ValueError('Expected three finite scores per tick')
    valid=row['valid']&np.isfinite(row['level'])
    old=np.where(valid,row['level'],0).astype(int)
    if np.any(old<0) or np.any(old>2):raise ValueError('Unknown survey level')
    i=np.arange(n)
    def summary(lag):
        local=smooth(row['local'],lag)
        wifi=smooth(row['wifi'],lag)
        field=smooth(row['mag'],lag)
        overall=smooth(row['mass'],lag)
        # Spatial scores are comparative, not normalized confidence estimates.
        score=local+1.5*wifi+.15*field+.1*overall
        return local,wifi,score
    local,wifi,score=summary(8)
    _,_,history=summary(32)
    vertical=(row['motion']>=.55)&valid[:,None]
    recent=smooth(vertical,4)*np.minimum(i+1,4)[:,None]
    long=smooth(vertical,32)*np.minimum(i+1,32)[:,None]
    best=score.argmax(1)
    early=np.where(valid,row['early'],0).astype(int)
    if np.any(early<0) or np.any(early>2):raise ValueError('Unknown proposed level')
    direction=np.sign(best-old)+1
    move=(long[i,direction]>=10)
    lead=score[i,best]-score[i,old]
    rise=lead-(history[i,best]-history[i,old])
    dw=wifi[i,best]-wifi[i,old]
    dl=local[i,best]-local[i,old]
    dual=valid&(best!=old)&(dl>0)&(dw>0)
    stronger=dual&(dl>=.15)&(lead>=.25)
    near=dual&(best==early)&(best-old==row['pending'])
    projection=(row['count']+recent[i,direction]>=26)&vertical[i,direction]
    votes={'anchored':near&projection,'early':near,'movement':stronger&move,
           'spatial':stronger&(dw>=.05)&(lead>=.5),
           'transition':dual&move&(rise>=.15)&(lead>=.15)}
    return old,valid,best,score,votes


class Latch:
    def __init__(self,policy):
        self.need={'anchored':2,'early':2,'movement':4,'spatial':8,'transition':4}[policy]
        self.limit=16 if policy in ('anchored','early') else 32
        self.base=self.active=self.candidate=None
        self.hits=self.age=self.doubt=0

    def step(self,level,valid,candidate,scores,vote):
        if not valid or not np.isfinite(level) or self.base!=level:
            self.active=self.candidate=None
            self.hits=self.age=self.doubt=0
            self.base=level if valid else None
            return level
        if self.active is None:
            if not vote or candidate==level:
                self.hits=0
                return level
            self.hits=1 if candidate!=self.candidate else self.hits+1
            self.candidate=candidate
            if self.hits<self.need:return level
            self.active=candidate
            self.hits=self.age=self.doubt=0
        if scores[int(level)]-scores[self.active]>.2:self.doubt+=1
        else:self.doubt=0
        if self.doubt>=4 or self.age>=self.limit:
            self.active=None
            self.hits=0
            return level
        self.age+=1
        return self.active


def predict(row):
    _,ok,best,score,votes=inputs(row)
    results={}
    for key,applicable in votes.items():
        decoder=Latch(key)
        results[key]=np.array([decoder.step(*obs) for obs in
            zip(row['level'],ok,best,score,applicable,strict=True)])
    return results


class Live:
    """One 0.5-second layer after sensor processing and the existing floor model."""
    def __init__(self,policy):
        self.buf=deque(maxlen=32)
        self.policy=policy
        self.latch=Latch(policy)

    def step(self,**sample):
        self.buf.append({k:np.array(sample[k],copy=True) for k in FIELDS})
        data={k:np.asarray([r[k] for r in self.buf]) for k in FIELDS}
        _,valid,best,score,votes=inputs(data)
        return self.latch.step(sample['level'],bool(valid[-1]),best[-1],score[-1],
                               votes[self.policy][-1])
