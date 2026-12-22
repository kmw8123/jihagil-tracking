"""The latest transmitter observation time is a lower bound on scan receipt."""
from dataclasses import dataclass
import numpy as np
from niloc_source.walk import _read, timeline, matrix
from . import CLOCKS


@dataclass(frozen=True)
class Scan:
    tick: float
    values: dict
    signature: frozenset


def groups(t0,end,bounds,values,addresses):
    if (not np.isfinite(values).all() or bounds.ndim!=2 or bounds.shape[1]!=2 or
            values.shape!=(len(addresses),7) or bounds[-1,1]!=-1 or
            np.sum(bounds[:-1,1])!=len(values) or np.any(bounds[:-1,1]<1)):
        raise ValueError('Invalid group framing')
    rows=[]
    previous=-np.inf
    last={}
    start=0
    for serial,n in bounds[:-1]:
        subset=values[start:start+n]
        names=addresses[start:start+n]
        start+=n
        if not np.all(subset[:,0]==serial):
            raise ValueError('Inconsistent scan numbers')
        tick=float(subset[:,1].max()-t0)
        if tick<0 or tick>end or tick<=previous:
            continue
        previous=tick
        items={}
        sig=set()
        for key,(_,t,rssi,*_) in zip(names,subset,strict=True):
            if t<t0 or tick-(t-t0)>2. or t<=last.get(key,-np.inf) or not -110<=rssi<=-5:
                continue
            last[key]=t
            items[key]=float(rssi)
            sig.add((key,float(t),int(rssi)))
        # Empty scans are valid receive events but cannot resolve a position.
        rows.append(Scan(tick,items,frozenset(sig)))
    return rows


def load(site,k):
    with _read(site,k) as f:
        t=timeline(f)
        t0=float(f['synced/time'][0])
        return groups(t0,t[-1],f['raw/w, 0ifi_scans'][:],f['raw/wifi_values'][:],
                      f['raw/wifi_address'][:,0])


def survey(site,k,rows):
    # Exclusively for the fit split, at observed time. Never a model input at test time.
    from niloc_motion import prepare
    if not any((s,i)==(site,k) for s,i,_ in prepare()['fit']):
        raise ValueError('Only fitted training locations belong in the atlas')
    with _read(site,k) as f:
        t=timeline(f)
        xy=matrix(f,'computed/aligned_pos',len(t),2)
    indices=t.searchsorted([r.tick for r in rows],side='right')-1
    if (indices<0).any():
        raise ValueError('Observation predates recording')
    return xy[indices,0]+1j*xy[indices,1]


def delivered(rows,clock,n):
    if clock not in CLOCKS:
        raise ValueError('Unsupported clock')
    end=-np.inf
    for j,r in enumerate(rows):
        delay=r.tick+1.
        if clock=='later':
            if j+1==len(rows):
                break
            delay=max(delay,rows[j+1].tick)
        now=int(np.ceil(delay))
        if (not r.values or now>n or now<end+(30 if clock=='sparse' else 1)):
            continue
        end=now
        yield now,j
