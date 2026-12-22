"""Translate past location hypotheses by the sensor/map displacement, per floor."""
import numpy as np
from collections import deque
from scipy.spatial.distance import cdist

def correct(path,t,support,*,memory=12.):
    """Use one vote per scan. Never feed a corrected floor back into the horizontal odometry."""
    if memory<0 or len(t)!=len(path) or np.any(np.diff(t)<=0):
        raise ValueError("Non-negative history and matching ordered estimates required")
    times,prob,centers=support
    if prob.shape!=(len(times),len(centers)) or np.any(np.diff(times)<=0):
        raise ValueError("Expected ordered, deduplicated scan predictions")
    out=path.copy()
    if not len(t) or not len(times):return out
    floors=np.unique(centers[:,2])
    indices={f:np.flatnonzero(centers[:,2]==f) for f in floors}
    history=deque()
    start=np.searchsorted(times,t[0]-2)
    offset=np.zeros(2)
    target=np.zeros(2)
    last=-np.inf
    for i,(s,row) in enumerate(zip(t,path,strict=True)):
        level=row[2]
        valid=np.isfinite(row).all()
        if not valid or (i and (not np.isfinite(path[i-1]).all() or
                      s-t[i-1]>1. or np.linalg.norm(row[:2]-path[i-1,:2])>3.)):
            history.clear()
            offset.fill(0.)
            target.fill(0.)
            last=-np.inf
        if i and path[i-1,2]!=level:
            # Do not drag an anchor from a different level to the new output.
            target.fill(0.)
            last=-np.inf
        while start<len(times) and times[start]<=s:
            j=start
            start+=1
            if not valid or level not in indices:continue
            # The common odometry at each callback is enough to propagate
            # every floor's landmarks without emitting a premature floor switch.
            history.append((j,row[:2].copy()))
            while len(history)>1 and times[history[0][0]] < times[j]-memory:
                history.popleft()
            ix=indices[level]
            z=centers[ix,:2]
            ids=np.array([q for q,_ in history])
            age=times[j]-times[ids]
            origins=np.stack([v for _,v in history])
            proposal=z[None,:,:]+(row[:2]-origins)[:,None,:]
            vote=prob[ids][:,ix]
            age_weight=np.exp(-age/8.)
            weight=vote*age_weight[:,None]
            # Unlikely distant alternatives still have finite weight.
            gap=np.linalg.norm(proposal-row[:2],axis=2)
            weight/=1+(gap/25.)**2
            # Consider all modes, not just a mean between separate corridors.
            pts=proposal.reshape(-1,2)
            w=weight.ravel()
            live=w>1e-5
            if not live.any():continue
            pts=pts[live]
            w=w[live]
            close=cdist(pts,pts)<=5.
            density=close@w
            best=int(density.argmax())
            if density[best]<.12*age_weight.sum():continue
            selected=close[best]
            center=(w[selected]@pts[selected])/density[best]
            target=.25*offset+.75*(center-row[:2])
            last=s
        if s-last>3.:target*=.96
        diff=target-offset
        offset+=diff/max(1.,float(np.linalg.norm(diff)))
        if valid:out[i,:2]+=offset
    return out
