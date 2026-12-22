"""Independent corroboration of a directed transition before changing displayed floor."""
import numpy as np
from .model import decide


def corroborate(level,valid,best,s,row,weight,policy):
    # Consecutive independent motion direction and local radio support.
    if policy not in ('inertia','agreement','both','evidence','sustained'):
        raise ValueError('Unknown context policy')
    sign=row['pending']
    i=np.arange(len(level))
    old=np.where(valid,level,0).astype(int)
    def past(x,n):
        c=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,axis=0)])
        return c[i+1]-c[np.maximum(i+1-n,0)]
    strong=past((row['motion']>=.55)&valid[:,None],32)
    wifi=past(row['wifi'],8)
    local=past(row['local'],8)
    diff=np.sign(best-old)+1
    moving=strong[i,diff]>=8
    radio=(wifi[i,best]>wifi[i,old])&(local[i,best]>local[i,old])
    if policy=='inertia':trigger=moving
    elif policy=='agreement':trigger=radio
    else:trigger=moving&radio
    if policy=='sustained':
        trigger &= row['count']>=12
    if policy=='evidence':
        # Keep a new floor while its local support is stronger, release on
        # a sustained preference for the primary floor.
        return decide(level,valid,best,s,sign,weight*trigger,'persist')
    return decide(level,valid,best,s,sign,weight*trigger,'confirm')


def concordant(anchors,q,screen,p,points):
    # Does the same-floor signal favour moving toward this trained exit?
    xy=screen[:,0]+1j*screen[:,1]
    zz=points[:,0]+1j*points[:,1]
    cand=np.flatnonzero(q>=.12)
    strength=np.zeros(len(q))
    for i in cand:
        m=points[:,2]==screen[i,2]
        def vote(z):
            return p[i,m]@np.exp(-.5*(abs(zz[m]-z)/4.)**2)
        if vote(anchors[i])>vote(xy[i]):strength[i]=q[i]
    return strength
