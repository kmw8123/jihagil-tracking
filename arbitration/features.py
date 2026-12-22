"""Paired candidate features, invariant to translation and to joint rotation."""
import numpy as np
from scipy.spatial import cKDTree
from recovery.selector import rolling,penalties
def describe(pf,beam,geo,s,o):
    n=len(pf);out=[]
    delta=s['delta']
    t=np.arange(n)
    gps=s['gps']
    p=np.cumsum(delta)
    good=np.isfinite(gps[:,2])&(gps[:,2]<60.)
    z=gps[:,0]+1j*gps[:,1]
    seen=np.maximum.accumulate(np.where(good,t,-1000))
    out.extend([np.minimum(t-seen,120),rolling(good,60),rolling(good,180),
        rolling(~o['valid'],60),rolling(abs(delta),60),rolling(abs(o['turn']),60)])
    a=pf[:,0]+1j*pf[:,1];b=beam[:,0]+1j*beam[:,1]
    out.extend([abs(a-b),rolling(abs(a-b),30)/np.minimum(30,t+1)])
    levels=geo['levels'];heights=geo.get('heights',levels*geo['height'])
    tree=cKDTree(geo['xyz']*[1,1,2])
    for q,path in [(a,pf),(b,beam)]:
        gap,_=tree.query(np.c_[path[:,:2],2*np.interp(path[:,2],levels,heights)])
        jumps=abs(np.diff(q,prepend=q[0]))
        angle=q[1:]-q[:-1]
        out.extend([penalties(path,geo,s),gap,abs(q-s['origin']),abs(abs(q-s['origin'])-abs(p))])
        err=np.where(good,abs(z-q)/np.maximum(7,gps[:,2]),0.)
        for lag in [10,40,120]:
            begin=np.maximum(0,t-lag)
            traveled=rolling(jumps,lag)
            forecast=rolling(abs(delta),lag)
            out.extend([rolling(err,lag)/np.maximum(1,rolling(good,lag)),
                        rolling(gap,lag)/np.minimum(t+1,lag),
                        abs(abs(q-q[begin])-abs(p-p[begin])),
                        rolling(jumps>2,lag),abs(traveled-forecast)])
    return np.log1p(np.column_stack(out).clip(min=0,max=1e4))
