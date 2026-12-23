"""Causal admission of proposals from two frozen tracking models."""
from collections import Counter
import numpy as np
from route_transfer.online import Tracker
from . import METHODS


class Receiver:
    def __init__(self):
        self.accepted={}
        self.pending=self.fresh=False
        self.start=self.last=self.floor=None
        self.count=Counter()

    def tick(self,now,level,packets):
        if self.last is not None and abs(now-self.last-.5)>1.e-6:
            raise ValueError('Expected one frame every half second')
        if self.floor!=level:
            self.pending=self.fresh=False
            self.start=now-.5 if self.last is None else now
        self.floor=level
        self.last=now
        for source,t,age in packets:
            if not (now-.500001<t<=now and 0.<=age<=5.):
                raise ValueError('Out-of-window observation')
            when=t-age
            self.count['delivered']+=1
            if when<self.start:
                self.count['previous_floor_or_initial']+=1
                continue
            self.pending=True
            if when<=self.accepted.get(source,-np.inf)+.25:
                self.count['repeated']+=1
                continue
            self.accepted[source]=when
            self.fresh=True
            self.count['accepted']+=1
        return self.pending,self.fresh

    def consume(self):
        self.pending=self.fresh=False


def schedule(w,keys):
    t=w['t']
    valid=(w['age']>=0.)&(w['age']<=5.)&(w['db']>-104.)&(w['time']>t[0]-.5)
    keep=np.zeros(len(valid),bool)
    for k,key in enumerate(keys):
        keep|=(w['kind']==k)&np.isin(w['source'],key)
    idx=np.flatnonzero(valid&keep)
    row=t.searchsorted(w['time'][idx])
    batches=[[] for _ in t]
    for k,j in zip(row,idx,strict=True):
        if k<len(t):
            batches[k].append((int(w['source'][j]),w['time'][j],w['age'][j]))
    return batches


def trace(a,b,shown,w,keys):
    t=w['t']
    n=len(t)
    if (n==0 or not np.isfinite(t).all() or not np.array_equal(a['t'][:n],t)
            or not np.array_equal(b['t'][:n],t) or not np.array_equal(a['origin'],b['origin'])
            or not np.isfinite(a['s'][:n]).all() or not np.isfinite(shown).all()):
        raise ValueError('Expected synchronized development tracks')
    batches=schedule(w,keys)
    policy={key:Tracker('research') for key in METHODS}
    result={key:shown.copy() for key in METHODS}
    active={key:np.zeros(n,bool) for key in METHODS}
    age=np.full(n,np.inf)
    last=-np.inf
    stream=Receiver()
    count=stream.count
    for i,now in enumerate(t):
        x,y,f=a['s'][i]
        if stream.floor!=f:
            last=-np.inf
        pending,new=stream.tick(now,f,batches[i])
        if new:
            last=now
        age[i]=now-last
        pick={key:() for key in METHODS}
        if i%2==0:
            count['windows']+=1
            count['arrivals']+=int(pending)
            count['distinct']+=int(new)
            j=i//2
            full=tuple(zip(a['z'][j],a['score'][j],strict=True))
            pick['original']=full
            if pending:
                pick['arrivals']=full
            if new:
                pick['separate']=pick['parallel']=full
            elif (age[i]>=3. and f==b['s'][i,2]==shown[i,2] and
                  np.isfinite(b['s'][i]).all() and np.any(b['score'][j]>0.)):
                pick['parallel']=tuple(zip(b['z'][j],b['score'][j],strict=True))
                count['fallback']+=1
            stream.consume()
        for key,tracker in policy.items():
            z=tracker.update(complex(x,y),f,a['v'][i],pick[key])
            result[key][i,:2]=z.real,z.imag
            active[key][i]=tracker.used
        if active['original'][i] and not new:
            count['updates_without_new']+=1
    np.testing.assert_array_equal(result['original'],shown)
    return result,active,age,count
