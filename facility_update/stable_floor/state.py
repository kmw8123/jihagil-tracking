"""One-way output layer. Stable declarations are never applied to the navigation state."""
from collections import deque
import numpy as np
from ..pressure_lead.candidate import trajectory
from ..decouple.display import overlay


def latch(committed,guarded,p,H,levels):
    result=committed.copy()
    level,ref=trajectory(p,H)
    recent=deque(maxlen=4)
    active=missing=cancel=0
    blocked=False
    for i,row in enumerate(committed):
        if (i==0 or level[i]!=level[i-1] or row[2]!=committed[i-1,2]
              or not np.isfinite(row).all() or row[2] not in levels):
            active=missing=cancel=0
            recent.clear()
            blocked=False
        if not np.isfinite(row).all() or row[2] not in levels:continue
        good=np.isfinite(p[i+1]) and p[i+1]>0
        z=-8434.5*np.log(p[i+1]/ref[i])/H if good else np.nan
        change=guarded[i,2]-row[2]
        vote=int(change) if good and abs(change)==1 and guarded[i,2] in levels else 0
        recent.append(vote)
        missing=0 if good else missing+1
        if blocked and abs(z)<.10:blocked=False
        if active:
            cancel=cancel+1 if active*z<=.25 else 0
            if cancel>=3 or missing>=3:
                active=cancel=0
                blocked=True
                recent.clear()
        elif not blocked and vote and recent.count(vote)>=3 and z*vote>=.40:
            active=vote
        result[i,2]+=active
    return result


def display(fixed,raw,p,H,levels):
    other=overlay(fixed,raw['base'][:,2],raw['strict'][:,2],p,H,levels)['guarded']
    stable=latch(fixed,other,p,H,levels)
    np.testing.assert_array_equal(fixed[:,:2],stable[:,:2])
    return dict(base=fixed,guarded=other,stable=stable)
