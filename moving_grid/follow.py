"""Separate the rate limit from decisions about horizontal position."""
from collections import deque
import numpy as np
from route_transfer.online import cap,dot


class Follow:
    def __init__(self,limit_only=False):
        self.window=deque(maxlen=12)
        self.limit_only=limit_only
        self.shown=self.level=self.anchor=None
        self.age=self.gap=0
        self.u=self.last=0j

    def tick(self,b,v,z,x):
        if not np.isfinite([v,z]).all() or len(x)!=14 or not np.isfinite(x).all():
            raise ValueError('Invalid candidate')
        self.gap+=1
        good=np.isfinite(b).all()
        if not good or self.level!=b[2]:
            self.window.clear()
            self.u=self.last=0j
            self.level=b[2] if good else None
            self.anchor=None
            self.age=0
        if not good:
            return None
        point=complex(*b[:2])
        first=self.shown is None
        if first:
            self.shown=point
        self.u+=v
        if self.limit_only:
            target=z
        else:
            p,other,_,_,level,ratio,_,signal=x[:8]
            residual=z-self.u
            reliable=(p>.26 and other<.58 and level>.28 and ratio>.55 and signal>.01)
            self.window.append((residual,reliable))
            votes=[a for a,q in self.window if q and abs(residual-a)<3.]
            distance=abs(point-z)
            need=3 if distance<8 else (5 if distance<18 else 8)
            if reliable and len(votes)>=need:
                avg=sum(votes)/len(votes)
                if self.anchor is None or abs(self.anchor-avg)>4.:
                    self.anchor=avg
                else:
                    self.anchor+=.4*(avg-self.anchor)
                self.age=0
            else:
                self.age+=1
            target=point
            if self.anchor is not None and self.age<=9:
                goal=self.anchor+self.u
                amount=.93 if abs(goal-point)>5 else .42
                if self.age>5:
                    amount*=(10-self.age)/5.
                target+=amount*(goal-point)
        diff=target-self.shown
        if (not self.limit_only and dot(diff,self.last)<-.3*abs(diff)*abs(self.last)
                and (abs(v)<.12 or dot(diff,v)<.45*abs(diff)*abs(v))):
            diff=.22*diff+.32*self.last+.28*v
        self.last=0j if first else cap(diff,1.5*self.gap)
        self.shown+=self.last
        self.gap=0
        return self.shown


def apply(a,limit_only):
    out=np.array(a['base'],dtype=float,copy=True)
    filt=Follow(limit_only)
    for i,row in enumerate(zip(a['base'],a['v'],a['z'],a['x'],strict=True)):
        pos=filt.tick(*row)
        if pos is not None:
            out[i,:2]=pos.real,pos.imag
    return out
