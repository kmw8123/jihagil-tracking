"""2 Hz storey controller. Uses only past independent observation times."""
from collections import deque
import numpy as np


class Storey:
    def __init__(self,levels,start):
        self.levels=np.unique(np.asarray(levels,float))
        if not len(self.levels) or not np.isfinite(self.levels).all() or start not in self.levels:
            raise ValueError('No known starting level')
        self.chosen=self.prior=int(self.levels.searchsorted(start))
        self.mag=deque(maxlen=16)
        self.radio=deque(maxlen=12)
        self.tick=-1
        self.last=-100
        self.corrected=-100
        self.increment=0

    def vector(self,p):
        if p is None:
            return None
        q=np.asarray(p,float)
        if (q.shape!=self.levels.shape or np.any(q<0) or not np.isfinite(q).all()
                or abs(q.sum()-1.)>1.e-5):
            raise ValueError('Bad storey probabilities')
        return q.copy()

    def consensus(self,bag,v,window,count,threshold,single=False):
        while bag and bag[0][0]<=self.tick-window:
            bag.popleft()
        if v is None:
            return None
        bag.append((self.tick,v))
        i=int(v.argmax())
        if single and v[i]>=.90:
            return i
        if len(bag)>=count:
            support=sum(int(q.argmax()==i) for _,q in bag)
            if support>=count and sum(q[i] for _,q in bag)>=threshold*len(bag):
                return i
        return None

    def update(self,prior,mag=None,radio=None):
        current=int(self.levels.searchsorted(prior))
        if current>=len(self.levels) or prior!=self.levels[current]:
            raise ValueError('Unknown motion estimate')
        m,r=self.vector(mag),self.vector(radio)
        self.tick+=1
        if current!=self.prior:
            diff=current-self.prior
            self.prior=current
            same=self.tick-self.corrected<=24 and self.increment*diff>0
            if not same:
                self.chosen=max(0,min(len(self.levels)-1,self.chosen+diff))
            self.increment=0
            self.last=self.tick
            self.radio.clear()
            self.mag.clear()
        if self.tick==0 or self.tick-self.last<6:
            return self.levels[self.chosen]
        air=self.consensus(self.radio,r,12,2,.65,True)
        field=self.consensus(self.mag,m,16,12,.85)
        selected=air if air is not None else field
        if selected is not None and selected!=self.chosen:
            self.increment=selected-self.chosen
            self.chosen=selected
            self.corrected=self.tick
            self.radio.clear()
            self.mag.clear()
        return self.levels[self.chosen]
