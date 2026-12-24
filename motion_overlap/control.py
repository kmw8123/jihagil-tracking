"""In-memory positive controls on permitted source waveforms. No trace is saved."""
import numpy as np
from . import HERE,digest,publish,require
from .scope import source,SPLITS
from .search import checked,CHANNELS
from .challenge import hashes,classify
from .windows import SECONDS,active


def clip(record,shift):
    """First supported active window. Selection never calls the overlap detector."""
    begin=max(v[0,0] for v in record.values())
    end=min(v[-1,0] for v in record.values())
    for pos in range(int(end-begin)-SECONDS+1):
        start=begin+pos
        left={}
        for key,raw in record.items():
            a,b=raw[:,0].searchsorted([start,start+SECONDS+1])
            left[key]=raw[a:b]
        if any(not len(v) for v in left.values()):
            continue
        origin=max(v[0,0] for v in left.values())
        if min(v[-1,0] for v in left.values())<origin+SECONDS:
            continue
        edges=origin+np.arange(SECONDS+1)
        for key,v in left.items():
            cuts=v[:,0].searchsorted(edges)
            if not active(v[cuts[0]:cuts[-1]],cuts-cuts[0],key):
                break
        else:
            right={}
            for key,raw in record.items():
                a,b=raw[:,0].searchsorted([start-.37,origin+SECONDS+.15])
                right[key]=raw[a:b].copy()
                right[key][:,0]+=shift
            return left,right
    return None


def code():
    return dict(hashes(),**{'motion_overlap/control.py':digest(HERE/'control.py')})


def positive_control(groups):
    before=code()
    result={}
    rng=np.random.default_rng(1237)
    for role in SPLITS:
        get=checked(groups[role])
        n=len(groups[role])
        tally=dict(records=n,eligible=0,exact=0,other=0)
        for i in range(n):
            src={key:get(i,key) for key in CHANNELS}
            pair=clip(src,rng.uniform(40,200)*(-1 if i%2 else 1))
            if pair is None:
                continue
            tally['eligible']+=1
            label=classify(*pair)
            tally['exact' if label=='exact' else 'other']+=1
        result[role]=tally
        print(role,tally)
    require(before==code(),'Source changed during control')
    return dict(source=before,control=result)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        publish('control',positive_control(source()))
