"""Rate-bounded tracking with current relative direction and robust innovation weighting."""
import numpy as np
from .model import variants

def stable(path,t,start,ref,step=None):
    # Target coordinates are horizontal, in metres. Never infer a level or
    # substitute a valid position during signal loss.
    result=path.copy()
    last=ref
    elapsed=start
    for i,(a,b,f) in enumerate(path):
        if not np.isfinite([a,b,f]).all():continue
        dt=t[i]-elapsed
        if dt<=0:raise ValueError('clock order')
        prev=last
        target=complex(a,b)
        if step is None:proposal=target
        else:
            # This direction estimate shares the IMU, but no coordinates,
            # with the coordinate learner. A large discrepancy may be a
            # radio outlier. Use a bounded correction, then test consistency
            # again against later observations.
            pred=prev+step[i]
            err=target-pred
            gain=.75/(1+abs(err)/5.)
            proposal=pred+gain*err
        diff=proposal-prev
        last=prev+diff*min(1.,3.*dt/max(abs(diff),1.e-9))
        result[i,:2]=last.real,last.imag
        elapsed=t[i]
    return result

def trials(path,o,d,s,a):
    state=variants(o,d,a)[0]['direct']
    motion=.5*state['old']*state['gyro']*np.exp(1j*np.angle(state['az']))
    args=path,d['t'],s[0],d['ref']
    return dict(raw=path,limit=stable(*args),motion=stable(*args,motion))
