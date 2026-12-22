"""Reject degenerate line oscillations. This flag is not a universal shake detector."""
import numpy as np
from accel_only.model import speed
from tracking.motion import at
from heldout_sources.ipin2017 import read_local
from heading_drift.run import verify
from .run import HERE

def checked(acc,t):
    v,ok=speed(acc,t)
    # A single-axis back-and-forth oscillation can masquerade as forward steps.
    # Detect high energy concentrated in one direction, invariant to fixed phone orientation.
    times=t[:,None]-np.arange(50)[None,:]*.02
    a,valid=at(acc,times,.08)
    a-=a.mean(1,keepdims=True)
    cov=np.swapaxes(a,1,2)@a/50.
    eigen=np.maximum(np.linalg.eigvalsh(cov),0.)
    total=eigen.sum(1)
    reject=valid.all(1)&(total>.35**2)&(eigen[:,:2].sum(1)<total*.005)
    return np.where(reject,0.,v),ok&~reject

def simulated(hz,amp,tilt=0.,noise=0.):
    t=np.arange(0.,20.,.01)
    # A fixed phone axis, zero horizontal displacement, synthetic input only.
    a=np.c_[t*0,t*0,9.80665+amp*np.sin(2*np.pi*t*hz)]
    c,s=np.cos(tilt),np.sin(tilt)
    a=a@np.array([[c,0,s],[0,1,0],[-s,0,c]])
    a+=np.random.default_rng(72).normal(0.,noise,a.shape)
    return np.c_[t,a],np.arange(2.,20.,.5)

def assess(a,t):
    v,ok=speed(a,t)
    vv,passing=checked(a,t)
    return dict(frames=len(t),usable=int(ok.sum()),rejected=int((ok&~passing).sum()),
                baseline_m=round(float(.5*v[ok].sum()),3),
                usable_m=round(float(.5*vv[passing].sum()),3))

if __name__=='__main__':
    result={}
    for key,params in [('stationary',(1,0)),('two',(2,3)),('four',(4,4)),
                       ('six',(6,7)),('tilted',(3,5,1.27,.06)),('noisy',(3,5,.48,.5))]:
        result[key]=assess(*simulated(*params))
    real=[]
    for name,x in read_local('validation'):
        if not len(x['GYRO']):
            t0=x['POSI'][0,0]
            t=t0+np.arange(1,int((x['ACCE'][-1,0]-t0)*2)+1)*.5
            real.append(assess(x['ACCE'],t))
    result['real_no_gyro_audit']={k:sum(r[k] for r in real) for k in ('frames','usable','rejected')}
    print(result)
    verify(HERE/'shake.json',result)
