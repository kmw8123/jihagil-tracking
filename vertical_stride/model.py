"""Causal, dimensionless horizontal stride scaling from barometric and inertial cues."""
import numpy as np
from floorflow.v3 import teacher_prob
from floors.model import smooth


def input_rows(o,v):
    n=len(v)
    if o['X'].shape!=(n,88) or o['p'].shape!=(n+1,) or not np.isfinite(v).all():
        raise ValueError('Check input clock and sensors')
    if n==0:raise ValueError('Missing samples')
    score=teacher_prob(o)
    p=o['p']
    if np.any(np.isfinite(p)&(p<=0.)):raise ValueError('Pressure must be positive')
    t=np.arange(1,n+1)
    baro=np.isfinite(p)
    rates=[]
    for lag in (4,10):
        j=(t-lag).clip(0)
        h=np.zeros(n)
        use=baro[t]&baro[j]
        h[use]=-8434.5*np.log(p[t[use]]/p[j[use]])/(.5*lag)
        rates.append(h)
    slow=smooth(np.c_[score,2*abs(v),abs(o['turn']),o['X'][:,50],o['X'][:,51]],8)
    vel,turn,a,b=slow[:,3:].T
    rate=.5*(rates[0]+rates[1])
    have=baro[t]&baro[(t-4).clip(0)]&baro[(t-10).clip(0)]
    # A weak signal contributes no correction; positive and negative pressure
    # slopes need not have the same effective horizontal walking speed.
    bar_strength=np.clip((abs(rate)-.08)/.26,0.,1.)
    imu_strength=np.clip((np.maximum(slow[:,0],slow[:,2])-.25)/.50,0.,1.)
    g=np.where(have,bar_strength,imu_strength)*o['valid']
    sign=np.where(have,np.sign(rate),np.sign(slow[:,2]-slow[:,0]))
    confidence=slow[:,0]+slow[:,2]
    return np.column_stack([g,g*sign,g*(vel-1.),g*(2*abs(v)-1.),
        g*have,g*confidence,g*np.clip(4.*turn,0.,1.),g*np.clip(abs(rate),0.,1.),
        g*(a-.4),g*(b-.4),g*sign*(vel-1.),g*have*sign])


def rescale(v,x,w):
    if len(v)!=len(x) or not np.isfinite(x).all():raise ValueError('Invalid features')
    beta=np.asarray(w,float)
    if beta.ndim!=1 or len(beta)>x.shape[1] or not np.isfinite(beta).all():
        raise ValueError('Invalid coefficients')
    return v*np.clip(1.+x[:,:len(beta)]@beta,.30,1.35)


def apply(o,v,w):
    return rescale(v,input_rows(o,v),w)
