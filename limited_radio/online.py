"""Bounded radio expert selection upstream of the existing motion-aligned screen."""
from collections import deque
import numpy as np
from walking_signal.stream import Grid, Walker
from walking_signal.screen import Screen


class ChannelGrid:
    """Choose a single location distribution per tick before the 30-second vote."""
    def __init__(self,full,mag,ble=None,*,boost=False):
        self.full=full
        self.mag=Grid(mag)
        self.special=Grid(ble) if ble is not None else None
        self.width=full.width
        self.cut=self.mag.width-12
        self.span=(self.width-self.mag.width)//2
        if self.cut<=0 or self.span<=6 or self.span*2!=self.width-self.mag.width:
            raise ValueError('Unexpected radio columns')
        if self.special is not None and self.special.width!=self.width:
            raise ValueError('Misaligned specialist')
        points=[self.full.pts,self.mag.pts]
        if self.special is not None:points.append(self.special.pts)
        self.pts=np.vstack(points)
        self.ble=deque(maxlen=12)
        self.absent=0
        self.left=0
        self.boost=boost
        self.choice=0

    def probability(self,x,ok):
        if x.shape!=(self.width,) or not np.isfinite(x).all():raise ValueError('Bad signal vector')
        radio=x[self.cut:self.cut+self.span]
        wifi=(radio[:-6]>0).any()
        b=radio[-6:]
        self.ble.append(b.copy())
        if wifi and self.absent>=12:self.left=12
        self.absent=0 if wifi else min(12,self.absent+1)
        strong=self.boost and self.left>0
        self.left=max(0,self.left-1)
        p=np.zeros(len(self.pts))
        first=len(self.full.pts)
        end=first+len(self.mag.pts)
        if wifi:
            self.choice=3 if strong else 1
            p[:first]=self.full.probability(x,ok)*(2. if strong else 1.)
        elif b[-1]>0 and self.special is not None:
            self.choice=2
            # BLE history is normalized by BLE-only presence, independently
            # of whether Wi-Fi arrived during the same six-second window.
            block=np.array(self.ble)
            q=np.zeros_like(x)
            q[:self.cut]=x[:self.cut]
            q[self.cut+self.span-6:self.cut+self.span]=b
            q[-18:-12]=block.sum(0)/max(1,(block[:,-1]>0).sum())
            q[-12:]=x[-12:]
            p[end:]=self.special.probability(q,ok)
        else:
            self.choice=0
            p[first:end]=self.mag.probability(np.r_[x[:self.cut],x[-12:]],ok)
        return p


class Limited:
    """A shared half-second tracker even across changes in signal availability."""
    def __init__(self,*,t0,ref,full,field,special=None,boost=False):
        self.tracker=Walker(t0=t0,ref=ref,model=full)
        self.tracker.grid=ChannelGrid(self.tracker.grid,field,special,boost=boost)
        self.screen=Screen(t0,ref)

    def step(self,t,prior,v,x,present,*,registered=True):
        q=self.tracker.step(t,prior,v,x,present,registered=registered)
        return self.screen.step(t,v,q['walk'])
