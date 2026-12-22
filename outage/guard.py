"""A bounded display transition based only on the time since the last event."""
import numpy as np
from route_transfer.online import cap


def cycle(t,events,phase):
    if phase not in (0,40,80):
        raise ValueError('Unknown cycle')
    return {k:x for k,x in events.items() if (t[k]-t[0]+.5+phase)%120.<60.}


def render(original,combined,events):
    if (original.shape!=combined.shape or original.ndim!=2 or original.shape[1]!=3 or
        not np.array_equal(np.isfinite(original),np.isfinite(combined)) or
        not np.array_equal(original[:,2],combined[:,2],equal_nan=True)):
        raise ValueError('Same floor and clock required')
    view = original.copy()
    last = None
    previous = -1
    seen = None
    for k,(old,new) in enumerate(zip(original,combined,strict=True)):
        if k in events:
            seen = k
        if not np.isfinite(old).all():
            continue
        weight = 0. if seen is None else min(1.,max(0.,(40-(k-seen))/30.))
        target = complex(*old[:2])+weight*complex(*(new[:2]-old[:2]))
        if last is not None:
            target = last+cap(target-last,1.5*(k-previous))
        last,previous = target,k
        view[k,:2] = target.real,target.imag
    return view
