"""Bounded-memory display-floor decision for the three-level survey with missing pressure."""
from collections import deque
import numpy as np


class DisplayFloor:
    def __init__(self,bank):
        self.bank=bank
        self.recent=deque(maxlen=32)
        self.walk=deque(maxlen=193)
        self.length=0.
        self.level=self.active=self.best=None
        self.since=self.hits=self.age=self.drop=0
        self.spent=False

    def support(self,src,dst):
        b=self.bank
        choose=(b.src==src)&(b.dst==dst)
        if not choose.any():return 0.
        now=self.walk[-1][0]
        high=0.
        for speed in (.8,1.,1.2):
            lag=np.rint(b.ticks[choose]*speed).astype(int)
            past=lag<len(self.walk)
            if not past.any():continue
            j=np.flatnonzero(choose)[past]
            prev,old,length=map(np.asarray,zip(*(self.walk[-int(i)-1] for i in lag[past])))
            origin=abs(prev-b.enter[j])
            end=abs(now-b.leave[j])
            distance=abs(self.length-length-b.walk[j])/np.maximum(3.,.3*b.walk[j])
            usable=(old==src)&(origin<9.)&(end<12.)&(distance<2.)
            err=(origin/4.)**2+(end/6.)**2+distance**2
            high=max(high,float(np.max(np.where(usable,np.exp(-.5*err),0.))))
        return high

    def step(self,position,v,valid,sign,motion,wifi,local,mag,mass):
        x,y,level=position
        evidence=np.array((wifi,local,mag,mass,motion),float)
        if (evidence.shape!=(5,3) or not np.isfinite(evidence).all() or not np.isfinite(v)
                or (np.isfinite(level) and level not in (0.,1.,2.)) or sign not in (-1,0,1)):
            raise ValueError('Invalid connector evidence')
        valid=bool(valid and np.isfinite(position).all())
        self.length+=abs(v)
        self.walk.append((complex(x,y),level,self.length))
        evidence[4]=(evidence[4]>=.55)&valid
        self.recent.append(evidence)
        if self.level!=level or not valid:
            self.level=level if valid else None
            self.active=self.best=None
            self.since=self.hits=self.age=self.drop=0
            self.spent=False
            return level
        self.since+=1
        r=np.asarray(self.recent)
        wifi,loc,field,overall=r[-8:,:4].mean(0)
        score=loc+1.5*wifi+.15*field+.1*overall
        base=int(level)
        k=int(np.argmax(score))
        if self.active is None:
            hit=(not self.spent and self.since>=24 and abs(sign)==1 and k==base+sign
                 and score[k]-score[base]>=.15 and loc[k]>loc[base] and wifi[k]>wifi[base]
                 and r[:,4,int(sign+1)].sum()>=8 and self.support(base,k)>=.12)
            self.hits=(1 if self.best!=k else self.hits+1) if hit else 0
            self.best=k
            if self.hits<4:return level
            self.active=k
            self.spent=True
        self.age+=1
        self.drop=self.drop+1 if score[base]-score[self.active]>.2 else 0
        if self.drop>=6 or self.age>60:
            self.active=None
            return level
        return self.active
