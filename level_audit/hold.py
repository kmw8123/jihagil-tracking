"""Causal level confirmation at 2 Hz. No truth coordinates or marker times."""
import numpy as np

# Delay if the preceding floor has strong support in the last three seconds.
# Always confirm at the deadline. A confirmed proposal is never rolled
# back just because support changes. None means require time only.
GRID = [(0,None)]+[(ticks,margin) for ticks in (1,2,3,4,6,8,12,16)
                   for margin in (None,-.20,0.,.20)]


def wait_intervals(start,level,points,p):
    if p.shape!=(len(level),len(points)) or not np.isfinite(start):
        raise ValueError('shape or initial floor')
    if not np.isfinite(points).all() or not np.isfinite(p).all() or np.any(p<0):
        raise ValueError('invalid evidence')
    # Prefix-only window. No radio or magnetic evidence is treated as a tie.
    past = np.r_[start,level[:-1]]
    changed = np.flatnonzero((past!=level)&np.isfinite(past)&np.isfinite(level))
    tx = np.arange(len(level))
    starts = np.maximum.accumulate(np.where(level==past,0,tx))
    out = []
    for i in changed:
        stop = min(len(level),i+16)
        j = np.arange(i,stop)
        j = j[starts[j]==i]
        q = p[max(i-5,0):stop]
        delta = q[:,points[:,2]==past[i]].sum(1)-q[:,points[:,2]==level[i]].sum(1)
        agg = np.cumsum(np.r_[0.,delta])
        r = j-max(0,i-5)+1
        avg = (agg[r]-agg[np.maximum(0,r-6)])/np.minimum(r,6)
        out.append((i,past[i],len(j),avg))
    return out


def apply(level,intervals,policy):
    ticks,margin = policy
    if list(policy) not in [list(item) for item in GRID]:raise ValueError('unregistered policy')
    result = level.copy()
    if ticks:
        # Pending estimates refer to the last accepted output. If a new
        # proposal interrupts, holding the output cannot create a ghost floor.
        for i,prev,n,a in intervals:
            length = min(ticks,n)
            if margin is not None:
                release = np.flatnonzero(a[:length]<margin)
                if len(release):length=int(release[0])
            result[i:i+length] = result[i-1] if i else prev
    return result


def confirm(start,level,points,p,policy):
    return apply(level,wait_intervals(start,level,points,p),policy)
