"""Causal scalar speed transfer. Inputs use receipt seconds and Android SI units."""
import os
import sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
from carry_distance import model,history

ARMS=('baseline','A','B','C','base_scale','common','gated')


def _sample(stream,q):
    if stream.ndim!=2 or stream.shape[1]!=4:
        raise ValueError('expected [receipt seconds, x, y, z]')
    if not len(stream):
        return np.zeros((len(q),3)),np.zeros(len(q),bool)
    if not np.isfinite(stream[:,0]).all() or np.any(np.diff(stream[:,0])<0):
        raise ValueError('unsorted receipt times')
    i=np.searchsorted(stream[:,0],q,side='right')-1
    u=stream[np.maximum(i,0),1:4]
    return u,(i>=0)&(q-stream[i,0]<=.080000001)&np.isfinite(u).all(1)


def windows(acc,gyr,t,start):
    """Use separate zero order holds at exactly the carry_distance 50Hz grid."""
    grid=t[:,None]-np.arange(99,-1,-1)/50
    q=np.unique(grid)
    # Same first-second warmup as the source model, with the sample at start
    # itself causally defined by the latest receipt at or before that time.
    a,va=_sample(acc,np.maximum(q,start))
    g,vg=_sample(gyr,np.maximum(q,start))
    good=(t>=start+1)&(va&vg)[np.searchsorted(q,grid)].all(1)
    if not good.any():
        return np.empty((0,120),'f4'),good
    joint=np.column_stack((q,a,g))
    return model.inputs(joint,t[good]),good


def context(x,good):
    it=np.flatnonzero(good)
    result=np.empty((len(x),154),'f4')
    for phase in (0,1):
        s=np.flatnonzero((it%2)==phase)
        if len(s):
            for block in np.split(s,np.flatnonzero(np.diff(it[s])!=2)+1):
                result[block]=history.contextual(x[block])
    return result


def candidates(acc,gyr,t,v,start):
    """Return baseline and carry A/B/C increments, plus replacement eligibility."""
    t=np.asarray(t,float)
    v=np.asarray(v,complex)
    if (t.ndim!=1 or v.shape!=t.shape or not np.isfinite(v).all()
        or not np.allclose(t,start+np.arange(1,len(t)+1)*.5,atol=1e-6,rtol=0)):
        raise ValueError('expected regular half-second increments')
    out=np.repeat(v[:,None],4,axis=1)
    x,good=windows(acc,gyr,t,start)
    if len(x):
        speed=[model.predictions(x,model.weights(),name).mean(0) for name in model.NAMES]
        speed.append(model.predictions(context(x,good),history.weights(),'history').mean(0))
        active=good&(abs(v)>0)
        out[active,1:]=((v[active]/abs(v[active]))[:,None]*.5
                        *np.column_stack(speed)[active[good]])
    return out,good&(abs(v)>0)


def design(out,ok):
    v=out[:,0]
    j=np.arange(1,len(v)+1)
    i=np.maximum(0,j-12)
    s=np.r_[0.,np.cumsum(2*abs(v))]
    gate=np.clip(((s[j]-s[i])/(j-i)-.45)/.85,0.,1.)[:,None]
    X=np.column_stack((out*(1-gate),out*gate))
    X[~ok]=0.
    return X,np.where(ok,0j,v)


def combine(out,ok,weights):
    X,f=design(out,ok)
    return np.column_stack((out,*[f+X@np.asarray(weights[k]) for k in ARMS[4:]]))
