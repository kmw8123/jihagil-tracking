"""Recover from a persistent distant error only when short and long histories agree."""
from collections import deque
import numpy as np
from route_transfer.online import cap,dot


class Recovery:
    def __init__(self):
        self.history=deque(maxlen=12)
        self.level=self.shown=None
        self.previous=self.u=self.offset=0j
        self.gap=0
        self.active=0
        self.misses=0
        self.anchor=None

    def tick(self,b,step,z,x,peak,power):
        if (not np.isfinite([step,z,peak,power]).all() or not 0.<=power<=1.00001 or
                len(x)!=14 or not np.isfinite(x).all()):
            raise ValueError('Invalid signals')
        self.gap+=1
        observed=np.isfinite(b).all()
        if not observed or b[2]!=self.level:
            self.history.clear()
            self.offset=self.previous=self.u=0j
            self.active=self.misses=0
            self.anchor=None
            self.level=b[2] if observed else None
        if not observed:
            return None
        self.u+=step
        here=complex(*b[:2])
        near=(abs(peak-z)<5. and power>.10)
        ok=(near and x[0]>.31 and x[1]<.55 and x[5]>.60 and x[4]>.35)
        proposal=.60*z+.40*peak if near else z
        residual=proposal-self.u
        self.history.append((residual,ok))
        votes=[s for s,good in self.history if good and abs(s-residual)<=4.]
        gap=abs(proposal-here)
        enough=3 if gap<10 else (5 if gap<22 else 8)
        supported=ok and len(votes)>=enough
        if supported:
            self.anchor=.50*residual+.50*sum(votes)/len(votes)
            self.misses=0
        else:
            self.misses+=1
        if self.anchor is not None and self.misses<=6:
            target=self.anchor+self.u
            error=target-here
            requested=(.78 if abs(error)>5. else .36)*cap(error,45.)
            self.active+=1
        else:
            requested=0j
        self.offset+=cap(.35*(requested-self.offset),.94)
        if abs(self.offset)<.01 and not requested:
            self.offset=0j
        if self.shown is None:
            self.shown=here
            self.gap=0
            return here
        diff=here+self.offset-self.shown
        if (self.offset and dot(diff,self.previous)<-.3*abs(diff)*abs(self.previous)
                and (abs(step)<.12 or dot(diff,step)<.5*abs(diff)*abs(step))):
            diff=.24*diff+.31*self.previous+.29*step
        if not self.offset and abs(diff)<=1.5*self.gap+1.e-9:
            self.previous=diff
            self.shown=here
        else:
            self.previous=cap(diff,1.5*self.gap)
            self.shown+=self.previous
        self.gap=0
        return self.shown


def apply(a,peaks,q):
    out=np.array(a['base'],dtype=float,copy=True)
    r=Recovery()
    for j,args in enumerate(zip(a['base'],a['v'],a['z'],a['x'],peaks,q,strict=True)):
        value=r.tick(*args)
        if value is not None:
            out[j,:2]=value.real,value.imag
    return out
