"""Causal estimate of how much to move toward a learned site observation."""
import numpy as np
from scipy.spatial import cKDTree
from .align import votes,shift
from heading_drift.arbiter import infer

FRACTIONS = np.arange(5)/4.


def lagged(x,n,start):
    return x[np.maximum(start,np.arange(len(x))-n)]


def features(d,points,p):
    a = d['prior']
    level = a[:,2]
    good = np.isfinite(a).all(1)
    base = np.where(good,a[:,0]+1j*a[:,1],0j)
    hist = np.cumsum(d['v'])
    reset = np.r_[True,level[:-1]!=level[1:]] | ~good
    index = np.arange(len(p))
    start = np.maximum.accumulate(np.where(reset,index,0))
    age = (index-start)*.5
    delta,confidence = votes(a,d['v'],points,p)
    z = points[:,0]+1j*points[:,1]
    q = np.where(points[None,:,2]==level[:,None],p,0.)
    top = np.argmax(q,axis=1)
    # The point distance features use only the corresponding survey model.
    gap = np.full(len(p),40.)
    for f in np.unique(points[:,2]):
        sel = good & (level==f)
        if sel.any():
            gap[sel] = cKDTree(points[points[:,2]==f,:2]).query(a[sel,:2])[0]
    static = [abs(delta),confidence,q.sum(1),q.max(1),np.sum(q**2,1),
              abs(base-z[top]),np.minimum(gap,40.),np.minimum(age,45.)]
    for lag in (4,12,24):
        def prev(x):return lagged(x,lag,start)
        move = hist-prev(hist)
        static.extend([abs(move),abs(base-prev(base)-move),abs(delta-prev(delta)),
                       abs(z[top]-prev(z[top])-move),prev(confidence)])
    # Sum of vote mass near each candidate, motion compensated. Keep only the most
    # probable 12 points for a small, fixed upper bound on the amount of work.
    width = min(q.shape[1],12)
    j = np.argpartition(-q,width-1,axis=1)[:,:width]
    val = np.take_along_axis(q,j,axis=1)
    loc = z[j]
    items = []
    for fraction in FRACTIONS:
        cand = base+fraction*delta
        cols = [np.full(len(p),fraction),abs(cand-base),abs(cand-z[top])]
        for lag in (0,4,8,16):
            def prev(x):return lagged(x,lag,start)
            at = cand-(hist-prev(hist))
            diff = abs(at[:,None]-prev(loc))
            m = prev(val)
            cols.extend([(m*np.exp(-.5*(diff/3.5)**2)).sum(1),
                         (m*np.exp(-.5*(diff/9.)**2)).sum(1)])
            if lag:
                cols.extend([abs(at-prev(cand)),abs(at-prev(base))])
        items.append(np.column_stack(static+cols))
    return np.nan_to_num(np.stack(items,axis=1)).astype('f4'),delta,confidence


def objective(distance):
    return .55*(distance<=5.)+.20*(distance<=3.)+.25/(1.+(distance/5.)**2)


def alternatives(d,points,p,w):
    x,delta,confidence = features(d,points,p)
    values = infer(x.reshape(-1,x.shape[-1]),w).reshape(x.shape[:2])
    best = FRACTIONS[np.argmax(values,axis=1)]
    prob = np.exp((values-values.max(1,keepdims=True))/.09)
    blend = (prob@FRACTIONS)/prob.sum(1)
    # Do not create a fresh track after absence or from only one sensor frame.
    valid = confidence>0.
    options = dict(greedy=best*valid,blend=blend*valid)
    return {k:shift(d['prior'],delta,g,d['t'],d['start'][0],d['ref'].item()) for k,g in options.items()}
