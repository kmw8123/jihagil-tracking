"""Verify active contiguous slices in the original row order of both channels."""
from dataclasses import dataclass
import numpy as np
from .search import TOL,EPS,CLOCK,EXACT_TIME,CHANNELS

SECONDS=8
MAX_GAP=.12
UNIQUE=24
RMS={'ACCE':.15,'GYRO':.015}
MOVING=6


@dataclass(frozen=True)
class Match:
    low: float
    high: float
    same: bool

    def compatible(self,other):
        spread=max(self.high,other.high)-min(self.low,other.low)
        if spread>2*CLOCK+EPS:
            return 0
        return 2 if self.same and other.same and spread<=EXACT_TIME+EPS else 1


def active(x,cuts,key):
    """The candidate must have multiple independent active seconds."""
    dt=np.diff(x[:,0])
    if len(dt)<SECONDS*UNIQUE-1 or dt.max()>MAX_GAP+EPS or x[-1,0]-x[0,0]<SECONDS-MAX_GAP-EPS:
        return False
    count=0
    for a,b in zip(cuts[:-1],cuts[1:],strict=True):
        if b-a<UNIQUE or np.count_nonzero(dt[a:b-1]>0)+1<UNIQUE:
            return False
        xyz=x[a:b,1:]
        power=np.sum((xyz-xyz.mean(0))**2)/len(xyz)
        count+=int(power>=RMS[key]**2)
    return count>=MOVING


def verify(left,right,cuts,j,key):
    i,k=cuts[0],cuts[-1]
    n=k-i
    if i<0 or j<0 or j+n>len(right) or n<SECONDS*UNIQUE:
        return None
    a=left[i:k]
    b=right[j:j+n]
    delta=b[:,0]-a[:,0]
    lo,hi=float(delta.min()),float(delta.max())
    if hi-lo>2*CLOCK+EPS or np.max(abs(a[:,1:]-b[:,1:]))>TOL[key]+EPS:
        return None
    bins=cuts-i
    if not (active(a,bins,key) and active(b,bins,key)):
        return None
    return Match(lo,hi,bool(np.array_equal(a[:,1:],b[:,1:])))


def confirm(a,b,primary,lags):
    """Return (single-channel finding, best simultaneous match) for one record pair."""
    other=next(k for k in CHANNELS if k!=primary)
    left,right=a[primary],b[primary]
    start=max(a[k][0,0] for k in CHANNELS)
    end=min(a[k][-1,0] for k in CHANNELS)
    n=int(np.floor(end-start+EPS))
    if n<SECONDS:
        return False,0
    times=start+np.arange(n+1)
    indices={k:a[k][:,0].searchsorted(times) for k in CHANNELS}
    second=a[other]
    peer=b[other]
    single=False
    best=0
    for lag in lags:
        for pos in range(n-SECONDS+1):
            picks=slice(pos,pos+SECONDS+1)
            cuts=indices[primary][picks]
            hit=verify(left,right,cuts,cuts[0]+lag,primary)
            if hit is None:
                continue
            single=True
            rest=indices[other][picks]
            if rest[0]>=len(second):
                continue
            base=second[rest[0],0]
            lo=peer[:,0].searchsorted(base+hit.high-2*CLOCK-EPS)
            hi=peer[:,0].searchsorted(base+hit.low+2*CLOCK+EPS,side='right')
            for q in range(lo,hi):
                corroborated=verify(second,peer,rest,q,other)
                if corroborated is None:
                    continue
                best=max(best,hit.compatible(corroborated))
                if best==2:
                    return True,2
    return single,best
