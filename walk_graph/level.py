"""Restart the existing radio descriptors on each detected floor boundary."""
from collections import Counter
import numpy as np
from signal_sequence import history as h


def starts(level):
    level=np.asarray(level)
    if level.ndim!=1 or not len(level) or np.isinf(level).any():
        raise ValueError('Expected a nonempty level sequence')
    return np.flatnonzero(np.r_[True,level[1:]!=level[:-1]])


def restarted(w,level,keys):
    # Slice packets on the same open left/closed right half-second bins used at inference.
    t=w['t']
    when=w['time']
    if (len(t)!=len(level) or not np.allclose(np.diff(t),.5,atol=1.e-6,rtol=0.)
            or not np.isfinite(t).all() or not np.isfinite(when).all() or np.any(np.diff(when)<0)):
        raise ValueError('Clock mismatch')
    begin=starts(level)
    all_rows=[]
    for a,b in zip(begin,np.r_[begin[1:],len(t)],strict=True):
        lo=t[a-1] if a else t[0]-.5
        i,j=when.searchsorted([lo,t[b-1]],side='right')
        cut={k:w[k][i:j] for k in h.PACKET}
        # Keep the same bin when the floating point open boundary rounds up.
        cut['t']=t[a:b].copy()
        if a and i<j and cut['time'][0]<=t[a]-.5:
            cut['time']=np.maximum(cut['time'],np.nextafter(t[a]-.5,np.inf))
        features=[]
        for raw in h.streams(cut,'full',keys):
            for shift,scale in ((0,4.),(10,3.),(20,2.)):
                x=np.zeros_like(raw)
                if shift<len(raw):
                    x[shift:]=raw[:len(raw)-shift]
                features.append(h.unit(np.maximum(x-5.,0.)**1.4)*scale)
        block=np.column_stack(features)
        if not np.isfinite(level[a]):
            block.fill(0.)
        all_rows.append(block)
    return np.vstack(all_rows)


def update(w,a,net,keys):
    from motion_radius import learn
    from moving_grid import check
    level=a['base'][:,2]
    x=learn.features(w,a['v'],level,keys,'research')
    original=x.copy()
    values=restarted(w,level,keys)
    n=len(level)//2
    if n:
        m=w['time'].searchsorted(w['t'][n-1],side='right')
        part={k:w[k][:m] for k in h.PACKET}
        part['t']=w['t'][:n]
        np.testing.assert_array_equal(values[:n],restarted(part,level[:n],keys))
    x[:,182:]=values
    np.testing.assert_array_equal(original[:,:182],x[:,:182])
    indices=starts(level)
    idx=np.arange(len(level))
    recent=indices[indices.searchsorted(idx,side='right')-1]
    diff=np.any(abs(x[:,182:]-original[:,182:])>1.e-6,axis=1)
    eligible=((recent>0)&((idx-recent)<29))|~np.isfinite(level)
    check(not (diff & ~eligible).any(),'Descriptors changed beyond possible tail')
    blank=np.all(x[:,182:]==0,axis=1)
    d=Counter(transitions=len(indices)-1,windows=int(eligible.sum()),affected=int(diff.sum()),
              old_only=int((blank&diff).sum()),walks=1,ticks=len(level),affected_walks=int(diff.any()))
    return learn.network.forward(x,net)[-1],d
