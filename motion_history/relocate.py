"""Relocate after sustained loss of map support without inferring a new floor."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def relocate(t,prior,previous,g,support):
    """An output hypothesis for lost tracks. No absolute location labels."""
    out=previous.copy()
    if not len(t):return out,0
    times,prob,centers=support
    grid=g['xyz']
    heights=g.get('heights',g['levels']*g['height'])
    gap=np.full(len(prior),np.inf)
    for level,h in zip(g['levels'],heights,strict=True):
        ix=(prior[:,2]==level)&np.isfinite(prior).all(1)
        rows=grid[abs(grid[:,2]-h)<=1.8,:2]
        if len(rows) and ix.any():gap[ix]=cKDTree(rows).query(prior[ix,:2])[0]
    near=(cdist(centers[:,:2],centers[:,:2])<=5.)&(centers[:,2,None]==centers[None,:,2])
    votes=prob@near
    wide=0
    last=None
    active=None
    n=0
    scan=times.searchsorted(t[0])
    for i,now in enumerate(t):
        level=prior[i,2]
        if not np.isfinite(prior[i]).all() or (i and (prior[i-1,2]!=level or now-t[i-1]>1)):
            last=active=None
            wide=0
        wide=wide+1 if gap[i]>10 and np.isfinite(gap[i]) else 0
        if gap[i]<5:
            last=active=None
        if active is not None and now-active[0]>14:active=None
        while scan<len(times) and times[scan]<=now:
            j=scan
            scan+=1
            if wide<6 or now-times[j]>1:continue
            same=centers[:,2]==level
            k=int(np.argmax(votes[j]*same))
            if not same[k] or votes[j,k]<.14:continue
            w=prob[j]*near[k]
            point=w@centers[:,:2]/w.sum()
            if last is not None and now-last[0]<=8.:
                error=point-last[1]-(prior[i,:2]-last[2])
                if np.linalg.norm(error)<=10.:
                    if active is None:n+=1
                    active=(now,point-.35*error,prior[i,:2])
            last=(now,point,prior[i,:2])
        if active is not None and np.isfinite(prior[i]).all():
            out[i,:2]=active[1]+prior[i,:2]-active[2]
    return out,n
